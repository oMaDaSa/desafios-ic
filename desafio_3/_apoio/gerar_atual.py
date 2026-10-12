"""Gera guia, slide e painel atuais exclusivamente dos registros da rodada sem imputação."""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

D3 = Path(__file__).resolve().parent.parent
OUT = D3 / "04_resultados/rodada_duracao_completa"
FINAL = OUT / "protocolo_final"
CSS = "../_apoio/recursos/estilo.css"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def n(value, places=4):
    return f"{value:.{places}f}".replace(".", ",")


def fmt_pairs(values):
    return " / ".join(n(v) for v in values)


def table(headings, body):
    return '<div class="table-wrap"><table><thead><tr>' + ''.join(f'<th>{html.escape(str(x))}</th>' for x in headings) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{x}</td>' for x in row) + '</tr>' for row in body) + '</tbody></table></div>'


def plot():
    summary = read(OUT / "resumo.json")
    sgd = read(FINAL / "sgd_plain_resumo.json")
    selected = summary["recommended"]
    runs = pd.read_csv(FINAL / "experimentos.csv")
    chosen = pd.read_csv(FINAL / "logs" / selected["run_ids"][0] / "curvas.csv")
    basic = pd.read_csv(FINAL / "logs/sgd_plain_base_s17/curvas.csv")
    stress = pd.read_csv(FINAL / "logs/diagnostico_adam_lr1_s17/curvas.csv")
    fig, axes = plt.subplots(4, 1, figsize=(11.7, 8.3), sharex=True)
    labels = [("val_mse", "Erro quadrático na validação"), ("grad_global", "Gradiente total"),
              ("theta_global", "Tamanho dos pesos"), ("lr", "Taxa de aprendizado")]
    for ax, (column, label) in zip(axes, labels):
        for data, name, color in [(basic, "SGD básico", "#9b6b34"), (chosen, "AdamW escolhido", "#087aa2")]:
            ax.plot(data.step, data[column], label=name, color=color, linewidth=1.5)
        ax.set_ylabel(label)
        ax.grid(alpha=.25)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Passos de treino")
    fig.suptitle("Desafio 3 — sinais do treino sem duração ausente", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, .96))
    svg = OUT / "sinais.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
    with PdfPages(D3 / "04_resultados/painel.pdf", metadata={"Title": "D3 - rodada sem duração ausente"}) as pdf:
        pdf.savefig(fig)
        plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(11.7, 8.3))
        for ax, column, label in zip(axes.flat,
            ["grad", "theta", "update", "rho"],
            ["Gradiente", "Pesos", "Atualização", "Atualização / pesos"]):
            for layer, color in [("hidden1", "#087aa2"), ("hidden2", "#ca7100"),
                                 ("hidden3", "#32943e"), ("head", "#8f4aad")]:
                ax.plot(chosen.step, chosen[f"{column}_{layer}"], label=layer, color=color)
            ax.set_title(label); ax.set_xlabel("Passos"); ax.grid(alpha=.25)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("Receita escolhida — medidas por camada", fontsize=16)
        fig.tight_layout(rect=(0, 0, 1, .95)); pdf.savefig(fig); plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(11.7, 8.3))
        lr = runs.query("phase == 'lr' and status == 'complete'")
        for optimizer, part in lr.groupby("optimizer"):
            axes[0].plot(part.lr, part.val_mae, "o-", label=optimizer)
        axes[0].set_xscale("log"); axes[0].set_xlabel("Taxa testada"); axes[0].set_ylabel("MAE na validação")
        axes[0].set_title("Busca de taxas: 800 passos"); axes[0].legend(); axes[0].grid(alpha=.25)
        comp = summary["comparisons"]
        names = ["SGD básico", "AdamW constante", "Muon + aquec.", "Muon cosseno", "AdamW + aquec."]
        means = ([sgd["mean"], comp["old_recipe_44"]["mean"]]
                 + [x["mean"] for x in read(FINAL / "receita_congelada.json")["confirmation"]])
        stds = ([sgd["std"], comp["old_recipe_44"]["std"]]
                + [x["std"] for x in read(FINAL / "receita_congelada.json")["confirmation"]])
        axes[1].errorbar(means, names, xerr=stds, fmt="o", capsize=4)
        axes[1].set_xlabel("MAE médio ± desvio entre sementes")
        axes[1].set_title("Confirmação e controle fixo: 2.400 passos")
        axes[1].grid(axis="x", alpha=.25)
        fig.suptitle("Busca e confirmação: mesma validação de 1.272 filmes", fontsize=16)
        fig.tight_layout(rect=(0, 0, 1, .95)); pdf.savefig(fig); plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(11.7, 8.3))
        for ax, column, label in zip(axes.flat,
            ["val_mse", "grad_global", "rho_global", "lr"],
            ["Erro quadrático", "Gradiente", "Atualização / pesos", "Taxa"]):
            ax.plot(stress.step, stress[column], color="#a33636")
            ax.set_title(label); ax.set_xlabel("Passos"); ax.grid(alpha=.25)
        fig.suptitle("Diagnóstico: Adam com taxa 1,0", fontsize=16)
        fig.tight_layout(rect=(0, 0, 1, .95)); pdf.savefig(fig); plt.close(fig)


def generate():
    s = read(OUT / "resumo.json")
    sgd = read(FINAL / "sgd_plain_resumo.json")
    prep = read(FINAL / "dados/preprocessamento.json")
    runs = pd.read_csv(FINAL / "experimentos.csv")
    rec = s["recommended"]
    test = s["test_2026"]
    first_test = s["test_2023_2025"]
    pred = pd.read_csv(OUT / "predicoes_2026_retrospectivo.csv")
    first = pred.loc[pred.id.eq(pred.id.iloc[0])].iloc[0]
    fixed_lr = n(rec["lr"], 6)
    best = s["lowest_confirmation"]
    diff = np.array(rec["values"]) - np.array(best["values"])
    basic_gain = np.array(sgd["values"]) - np.array(rec["values"])
    optimizer_names = {"sgd": "SGD com momento", "nesterov": "SGD com Nesterov",
                       "adam": "Adam", "adamw": "AdamW", "muon": "Muon + AdamW na saída"}
    schedule_names = {"constant": "Constante", "cosine": "Cosseno",
                      "warmup_cosine": "Aquecimento + cosseno", "step": "Degraus"}
    rate = lambda value: f"{value:.6g}".replace(".", ",")
    basic_lr = rate(sgd["lr_selected"])
    basic_trials = runs.loc[runs.phase.eq("sgd_plain_lr")].sort_values("lr")
    assert len(basic_trials) == 5
    assert set(basic_trials.schedule) == {"constant"}
    assert set(basic_trials.seed) == {17}
    assert set(basic_trials.steps) == {800}
    basic_rate_list = "; ".join(rate(value) for value in basic_trials.lr)
    basic_winner = basic_trials.loc[basic_trials.val_mae.idxmin()]
    assert math.isclose(basic_winner.lr, sgd["lr_selected"])
    basic_rows = []
    for row in basic_trials.itertuples():
        href = f"../04_resultados/rodada_duracao_completa/protocolo_final/logs/{row.run_id}/config.json"
        basic_rows.append((rate(row.lr), n(row.val_mae), "Escolhida" if row.run_id == basic_winner.run_id else "—",
                           f'<a href="{href}">Registro</a>'))
    basic_table = table(["Taxa constante", "MAE após 800 passos", "Decisão", "Evidência"], basic_rows)
    trial = runs.loc[runs.phase.eq("lr")].copy()
    schedule_trials = runs.loc[runs.phase.eq("schedule")].copy()
    assert set(trial.optimizer) == set(optimizer_names)
    assert trial.groupby("optimizer").lr.nunique().min() >= 5
    assert set(schedule_trials.optimizer) == {"adamw", "muon"}
    assert all(set(part.schedule) == set(schedule_names)
               for _, part in schedule_trials.groupby("optimizer"))
    best_rates = read(FINAL / "selecao_taxas.json")
    rate_overview = []
    rate_detail = []
    for opt in optimizer_names:
        part = trial.loc[trial.optimizer.eq(opt)].sort_values("lr")
        values = " · ".join(rate(v) for v in part.lr)
        best_run = best_rates[opt]
        rate_overview.append((optimizer_names[opt], str(len(part)),
                              f"<code>{values}</code>", rate(best_run["config"]["lr"]),
                              n(best_run["val_mae"])))
        for row in part.itertuples():
            href = f"../04_resultados/rodada_duracao_completa/protocolo_final/logs/{row.run_id}/config.json"
            rate_detail.append((optimizer_names[opt], rate(row.lr), n(row.val_mae),
                                f'<a href="{href}">Registro</a>'))
    rate_table = table(["Otimizador", "Taxas", "Valores testados", "Melhor taxa", "MAE nessa taxa"], rate_overview)
    rate_detail_table = table(["Otimizador", "Taxa", "MAE após 800 passos", "Evidência"], rate_detail)
    schedule_rows = []
    for opt in ("adamw", "muon"):
        for schedule in schedule_names:
            row = schedule_trials.loc[schedule_trials.optimizer.eq(opt) & schedule_trials.schedule.eq(schedule)].iloc[0]
            href = f"../04_resultados/rodada_duracao_completa/protocolo_final/logs/{row.run_id}/config.json"
            schedule_rows.append((optimizer_names[opt], rate(row.lr), schedule_names[schedule],
                                  n(row.val_mae), f'<a href="{href}">Registro</a>'))
    schedule_table = table(["Otimizador", "Taxa mantida", "Esquema da taxa", "MAE após 800 passos", "Evidência"], schedule_rows)
    confirmation = read(FINAL / "receita_congelada.json")["confirmation"]
    confirm_rows = []
    for item in confirmation:
        first_id = item["run_ids"][0]
        href = f"../04_resultados/rodada_duracao_completa/protocolo_final/logs/{first_id}/config.json"
        confirm_rows.append((optimizer_names[item["optimizer"]] + " · " + schedule_names[item["schedule"]],
                             f"{n(item['mean'])} ± {n(item['std'])}", fmt_pairs(item["values"]),
                             f'<a href="{href}">Registro</a>'))
    confirm_table = table(["Finalista", "Média ± desvio", "Sementes 17 / 29 / 43", "Evidência"], confirm_rows)
    protocol_html = f'''<section id="experimentos"><span class="section-number">5 / O QUE TESTAMOS</span><h2>Como procuramos uma maneira de treinar?</h2>
<p><b>Ponto de partida:</b> uma MLP treinada com SGD sem momento e taxa constante. A regra é simples: calcular o gradiente de um lote e corrigir os pesos na direção que reduz o erro. Isso dá uma base para avaliar o que aprendemos sobre otimizadores e variação da taxa. Comparamos as taxas {basic_rate_list} na validação; a escolhida foi <b>{basic_lr}</b>. Os números de cada tentativa estão logo abaixo.</p>
<h3 id="taxas-sgd">A busca da taxa para o SGD básico</h3><p>Cada linha é um treino com SGD <b>sem momento</b>, taxa <b>constante</b>, semente 17 e <b>800 passos</b>; calculamos o MAE nos mesmos 1.272 filmes de validação. O menor MAE foi <b>{n(basic_winner.val_mae)}</b>, com taxa <b>{rate(basic_winner.lr)}</b>. A taxa 0,1 chegou perto, com MAE {n(basic_trials.iloc[-1].val_mae)}, mas foi pior nesta triagem.</p>
{basic_table}
<p>Treinamos a taxa escolhida novamente por <b>2.400 passos</b> nas sementes 17, 29 e 43. Os MAEs foram <b>{fmt_pairs(sgd['values'])}</b>, média <b>{n(sgd['mean'])}</b>. A diferença entre o MAE de 800 passos e os resultados de 2.400 passos vem também do tempo de treino; compare opções dentro da mesma etapa.</p>
<p>O <a href="enunciado.pdf#page=2">enunciado, p. 2</a>, pede uma busca em etapas. Procuramos uma <b>taxa de aprendizado</b> adequada para cada otimizador. Taxa é o tamanho do ajuste nos pesos. Depois comparamos <b>esquemas de variação da taxa de aprendizado</b> (<i>learning rate schedules</i>): regras que mantêm, aumentam ou reduzem a taxa ao longo dos passos. No código, <code>schedule</code> identifica a regra e <code>schedule_factor()</code> calcula a taxa usada em cada passo. Não cruzamos cada otimizador e cada taxa com todos os esquemas.</p>
<ol><li><b>Buscar taxas:</b> cinco configurações do protocolo, pelo menos cinco taxas cada, uma semente e 800 passos. O esquema fica igual para todos: aquecimento + cosseno.</li><li><b>Comparar esquemas:</b> pegamos os dois melhores da busca curta, AdamW e Muon, mantemos a taxa escolhida para cada um e testamos quatro esquemas.</li><li><b>Confirmar:</b> as três combinações com menor MAE na etapa curta são treinadas por 2.400 passos, com as sementes 17, 29 e 43.</li><li><b>Comparar com a base:</b> colocamos o SGD sem momento e a receita escolhida na mesma validação, com 2.400 passos e as três sementes.</li></ol>
<p>Em todas as comparações desta rodada, a rede tem as mesmas 44 entradas e três camadas de 32 neurônios; o lote tem 128 filmes; a validação tem os mesmos 1.272 filmes. Dentro de uma etapa, todos recebem o mesmo número de passos. Medimos o MAE no <b>último passo</b>; quanto menor, melhor. O protocolo original testa cinco configurações: SGD com momento, sua variante Nesterov, Adam, AdamW e Muon (que usa AdamW na saída). O SGD sem momento é a sexta configuração, acrescentada apenas como base.</p>
<p><b>Duas referências diferentes:</b> <b>SGD sem momento</b> é a base de comparação entre maneiras de treinar o MLP; a <b>mediana fixa do treino</b> é um palpite sem rede. O SGD com momento 0,9 da lista do professor é outra configuração, mais avançada que a base.</p>
<h3 id="otimizadores">Antes da tabela: o que cada otimizador faz?</h3>
<p>O <code>erro.backward()</code> calcula o <b>gradiente</b>: para cada peso da rede, um número que indica como o erro mudaria se aquele peso aumentasse um pouco. Se o gradiente de um peso é positivo, diminuir esse peso tende a diminuir o erro. O otimizador recebe esses gradientes e decide <b>o tamanho e a direção do passo</b> que muda os pesos. Todos os testes abaixo usam a mesma MLP e calculam o mesmo erro quadrático; mudamos a regra de atualização.</p>
<div class="formula">Exemplo de um único peso, sem os ajustes extras: peso = 2; gradiente = +0,4; taxa = 0,1.<br>Passo simples: novo peso = 2 − 0,1 × 0,4 = 1,96.</div>
<p>Um <b>passo</b> usa um lote de 128 filmes para calcular os gradientes e atualizar a rede uma vez. “SGD” vem de usar amostras em vez de calcular o gradiente de todos os 35.470 filmes a cada passo. As contas resumidas a seguir mostram a ideia; no código também limitamos gradientes muito grandes e aplicamos redução dos pesos. O número 0,9 ou 0,95 abaixo diz quanto do movimento anterior fica guardado.</p>
<ol>
<li><b>SGD com momento:</b> soma o gradiente de agora com parte dos anteriores, como uma memória da direção em que vinha andando. No nosso código, <code>memória_nova = 0,9 × memória_anterior + gradiente_atual</code>; depois <code>peso_novo = peso − taxa × memória_nova</code>. Se a memória era +0,5 e o gradiente atual +0,4, a direção usada vira +0,85. Isso evita reagir apenas ao último lote.</li>
<li><b>Nesterov:</b> é o mesmo SGD com momento, mas dá uma correção olhando também o gradiente atual na direção prevista. Primeiro calcula a mesma memória; em seguida usa <code>direção = gradiente_atual + 0,9 × memória_nova</code>. No exemplo, a direção seria 0,4 + 0,9 × 0,85 = 1,165. É a variante com <code>nesterov=True</code> do PyTorch; o código não recalcula literalmente o gradiente em outro ponto.</li>
<li><b>Adam:</b> guarda duas médias para <b>cada peso</b>: uma dos gradientes, que indica direção (<code>m = 0,9 × m_anterior + 0,1 × g</code>), e outra dos gradientes ao quadrado, que indica tamanho habitual (<code>v = 0,999 × v_anterior + 0,001 × g²</code>). O passo é, aproximadamente, <code>taxa × m / (√v + ε)</code>. Assim pesos com gradientes de escalas diferentes recebem passos adaptados. No início, Adam corrige essas médias porque elas começaram em zero; <code>ε</code> evita divisão por zero.</li>
<li><b>AdamW:</b> usa as mesmas duas médias do Adam para escolher o passo, mas trata a <b>redução dos pesos</b> separadamente: além do passo adaptado, encolhe o peso em <code>taxa × 0,01 × peso</code>. No Adam usado aqui, essa redução entra no gradiente <em>antes</em> de formar as médias; no AdamW, não contamina essas médias. Aplicamos a redução às matrizes de pesos; os vieses ficam fora. <b>AdamW não é só um Adam com taxa diferente.</b></li>
<li><b>Muon:</b> usa momento 0,95 e a correção de Nesterov: <code>B = 0,95 × B_anterior + g</code> e <code>direção = g + 0,95 × B</code>. Depois aplica cinco iterações do cálculo Newton–Schulz à <b>matriz inteira</b> dessa direção. O resultado é uma atualização aproximadamente ortogonalizada: suas direções ficam mais equilibradas, em vez de ajustar cada peso separadamente como Adam. A taxa ainda é ajustada conforme o formato da matriz. Isso vale só para as matrizes de pesos das camadas internas; os vieses e a camada de saída da nossa MLP são atualizados por <b>AdamW auxiliar</b>. Por isso o experimento “Muon” usa dois otimizadores no mesmo treino.</li>
</ol>
<p>Em termos de código, <code>erro.backward()</code> produz os gradientes e <code>optimizer.step()</code> aplica uma dessas regras. Veja a seleção real em <a href="../03_codigo/treino.py"><code>make_optimizers()</code></a>: SGD e Nesterov usam momento 0,9; Muon usa 0,95, Nesterov e cinco passos de Newton–Schulz. As definições matemáticas completas estão na documentação do PyTorch para <a href="https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html">SGD/Nesterov</a>, <a href="https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html">Adam</a>, <a href="https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html">AdamW</a> e <a href="https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html">Muon</a>; o guia continua legível sem abrir esses links.</p>
<h3>1. Quais taxas testamos nos cinco otimizadores pedidos?</h3><p>Esta é uma busca diferente da tabela do SGD básico: aqui usamos aquecimento + cosseno, ainda com semente 17 e 800 passos. Começamos com valores espaçados por multiplicação, para cobrir taxas pequenas e grandes. Se a melhor ficasse na ponta da lista, ampliávamos a lista: ocorreu com Adam e AdamW. Por isso há 6 taxas para Adam e 8 para AdamW, em vez de apenas 5. A tabela mostra os valores <b>usados de fato</b>, a taxa vencedora de cada configuração e seu MAE na validação.</p>
{rate_table}
<p>Exemplo: no AdamW a taxa 0,1 teve MAE 0,5219 nessa triagem. A tabela não diz que 0,1 é a melhor taxa universal: mostra apenas o resultado deste treino curto. Muon (0,5212) e AdamW (0,5219) foram os dois melhores nesta etapa. Para o Muon, a parte auxiliar AdamW recebeu a taxa 0,1 encontrada para o AdamW, como pede o enunciado.</p>
<details><summary>Consulta: MAE e registro de cada uma das taxas</summary>{rate_detail_table}</details>
<h3>2. O que fizemos com os quatro esquemas da taxa?</h3><p>Agora a taxa escolhida de cada otimizador fica fixa na comparação: AdamW com 0,1 e Muon com 0,031623. Mudamos só a regra de variação: <b>constante</b> mantém a taxa; <b>cosseno</b> a diminui aos poucos; <b>aquecimento + cosseno</b> sobe no começo e depois diminui; <b>degraus</b> faz quedas em pontos definidos. São oito treinos, ainda com semente 17 e 800 passos.</p>
{schedule_table}
<p>Os três menores MAEs dessa tabela foram Muon com aquecimento + cosseno, AdamW com aquecimento + cosseno e Muon com cosseno. Só essas três combinações seguiram para a confirmação exigida.</p>
<h3>3. Uma tentativa só bastaria?</h3><p>Não. Com 2.400 passos e três sementes, o resultado mudou. A tabela abaixo mostra a média, a variação entre as três repetições e os valores individuais. <b>Não compare diretamente</b> seus números com os de 800 passos: o tempo de treino é diferente.</p>
{confirm_table}
<p>Muon com aquecimento + cosseno teve a menor média, {n(best['mean'])}. Porém, seus resultados variaram de {n(min(best['values']))} a {n(max(best['values']))}. A combinação AdamW com aquecimento, que parecia ótima aos 800 passos, terminou com média {n(s['protocol_auto_selected']['mean'])} nos treinos completos. A triagem curta ajuda a selecionar candidatos; não prova qual será melhor após mais passos.</p>
<h3>4. Por que a receita final é AdamW constante?</h3><p>Além dos três finalistas, repetimos como <b>controle</b> a receita AdamW constante com taxa {fixed_lr}, já escolhida numa rodada anterior, usando os mesmos 2.400 passos, três sementes e 1.272 filmes. Ela obteve <b>{n(rec['mean'])} ± {n(rec['std'])}</b>. Esse controle não foi uma das três combinações escolhidas pela triagem curta; está registrado à parte. Sua média foi menor que a da escolha automática ({n(s['protocol_auto_selected']['mean'])}) e ficou apenas <b>{n(diff.mean())}</b> ponto acima da menor média do Muon, diferença menor que a variação pareada ({n(diff.std(ddof=1))}). Mantivemos a receita mais simples, <b>sem afirmar que AdamW venceu Muon</b>.</p>
<h3>5. Receita escolhida versus base SGD</h3><p>Na <a href="#taxas-sgd">busca das cinco taxas do SGD básico</a>, a escolhida foi <b>{rate(sgd['lr_selected'])}</b>. Com 2.400 passos nas sementes 17, 29 e 43, usando os mesmos dados, MLP, lotes e corte de gradiente do AdamW, a média do SGD foi <b>{n(sgd['mean'])} ± {n(sgd['std'])}</b>, ante <b>{n(rec['mean'])} ± {n(rec['std'])}</b> do AdamW constante (taxa {fixed_lr}).</p>
<p>O AdamW reduziu o MAE em média <b>{n(basic_gain.mean())}</b> ponto em relação ao SGD básico, mas as diferenças por semente foram <b>{fmt_pairs(basic_gain)}</b>, com desvio pareado <b>{n(basic_gain.std(ddof=1))}</b>. Uma semente favoreceu o SGD. Portanto, o AdamW teve média menor nestes treinos, mas <b>não demonstramos vantagem consistente</b> com três sementes.</p>
<p>Arquivos da referência básica: <a href="../04_resultados/rodada_duracao_completa/protocolo_final/sgd_plain_resumo.json">resumo</a>, <a href="../03_codigo/sgd_referencia.py">código</a> e <a href="../04_resultados/rodada_duracao_completa/protocolo_final/logs/sgd_plain_base_s17/config.json">execução da semente 17</a>.</p>
<p>Veja o <a href="../03_codigo/protocolo.py">código do protocolo</a>, o <a href="../04_resultados/experimentos.csv">índice integral de execuções</a>, as <a href="../04_resultados/rodada_duracao_completa/protocolo_final/selecao_taxas.json">taxas selecionadas</a>, os <a href="../04_resultados/rodada_duracao_completa/protocolo_final/candidatos.json">três candidatos</a> e a <a href="../04_resultados/rodada_duracao_completa/receita_recomendada.json">decisão final</a>. O painel reúne as curvas de perda, gradiente, pesos e taxa.</p></section>'''
    test_scores = test["mae"]
    run_count = sum(len(pd.read_csv(p)) for p in [OUT / "controle_43/experimentos.csv", FINAL / "experimentos.csv"])
    genre_count = len(prep["genres"]) + 2
    lang_count = len(prep["languages_min100_train"]) + 1
    assert genre_count + lang_count + 4 == 44
    guide = f'''<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Desafio 3 — guia atual</title><link rel="stylesheet" href="{CSS}"></head><body>
<header class="hero"><p class="eyebrow">GBC073 · Desafio 3 · Matheus e Vanessa</p><h1>Prever notas de filmes, <span class="accent">do começo</span></h1><p class="lead">Agora só usamos filmes que têm duração válida. Você conhece MLP; o resto está explicado na ordem em que acontece.</p><div class="links"><a class="button primary" href="#problema">Começar</a><a class="button" href="../02_apresentacao/apresentacao_desafio3.html">Ver apresentação</a><a class="button" href="../04_resultados/painel.pdf">Painel PDF</a></div></header>
<div class="study-layout"><nav class="toc"><strong>Nesta ordem</strong><a href="#problema">1. O problema</a><a href="#dados">2. Os filmes</a><a href="#entradas">3. Entradas da rede</a><a href="#treino">4. Treino e erro</a><a href="#experimentos">5. Comparações</a><a href="#otimizadores">↳ O que faz cada otimizador</a><a href="#teste">6. Resultado e limite</a><a href="#defesa">7. Para apresentar</a></nav><main class="study-content">
<section id="problema"><span class="section-number">1 / O PROBLEMA</span><h2>O que queremos prever?</h2><p>Queremos estimar a <b>nota média no TMDB</b> de um filme, um número de 0 a 10. A resposta conhecida no CSV chama-se <code>vote_average</code>. Uma previsão de 6,4 para um filme cuja nota observada é 7,0 erra 0,6 ponto.</p><div class="flow"><span>Data + gêneros + idioma + duração</span><i>→</i><span>MLP</span><i>→</i><span>Nota estimada</span></div><p>É um problema de <b>regressão</b>, porque a saída é um número. A base é do TMDB; <code>imdb_id</code> é só um identificador, não uma nota do IMDb.</p><p>Antes do D3, os desafios usavam dados do professor. O primeiro modelo de filmes surgiu aqui. A <b>base de comparação do MLP</b> é SGD sem momento e taxa constante {rate(sgd['lr_selected'])}, com MAE médio {n(sgd['mean'])} após 2.400 passos em três sementes. Comparamos as outras formas de treino com essa referência nos mesmos filmes. A <a href="#taxas-sgd">busca dessa taxa</a> aparece na seção de experimentos. A mediana das notas do treino é outra referência, sem rede.</p></section>
<section id="dados"><span class="section-number">2 / ESCOLHER FILMES</span><h2>O que fizemos com os CSVs?</h2><p>Os 107 CSVs originais continuam intactos. Juntamos as linhas, deixamos uma por <code>id</code> (a de mais votos), exigimos estreia no período, nota entre 0 e 10 e pelo menos <b>10 votos</b>. Depois excluímos os filmes cuja <code>runtime</code> está vazia, não é um número finito ou é menor ou igual a zero. Zero nesse campo não significa filme de zero minuto: representa duração não informada.</p><pre><code>runtime = pd.to_numeric(frame.runtime, errors="coerce").to_numpy(dtype=float)
validos = np.isfinite(runtime) &amp; (runtime &gt; 0)
frame = frame.loc[validos].copy()</code></pre><p>Essa regra retirou <b>57</b> filmes do treino e <b>2</b> da validação. Ficaram <b>35.470</b> filmes de treino, até 2020, e <b>1.272</b> de validação, de 2021–2022. Aplicamos a mesma regra aos períodos de teste; em 2026 restaram 385 filmes elegíveis.</p><div class="callout"><b>Por que não apagar linhas sem orçamento ou estúdio?</b><p>Essas colunas <b>não entram</b> no modelo atual. Exigimos apenas valores necessários às entradas usadas. Excluir por uma coluna ignorada faria perder filmes sem ajudar a rede.</p></div><p>O <code>vote_count</code> só decide elegibilidade; não vira entrada. <code>vote_average</code> é a resposta que queremos prever. Bilheteria e popularidade atual também ficam fora porque podem mostrar acontecimentos após a estreia.</p><p>O treino ajusta os pesos; a validação compara opções. Os dois períodos de teste já foram vistos em campanhas anteriores. Por isso a avaliação atual neles é <b>retrospectiva</b>, não uma prova independente de melhora.</p></section>
<section id="entradas"><span class="section-number">3 / TRANSFORMAR CADA FILME</span><h2>De uma linha do CSV para 44 números</h2><p>O MLP recebe números. Da data guardamos três: ano ajustado à escala do treino e dois números para o mês. Para os gêneros, cada gênero conhecido ganha uma posição. Num exemplo com quatro posições na ordem <code>[12, 18, 27, 53]</code>, o filme com IDs <code>[27, 53]</code> vira <code>[0, 0, 1, 1]</code>. Cada 1 significa “tem esse gênero”; a lista de IDs <b>não vira um número único</b>. Há posições extras para gênero vazio ou desconhecido.</p><p>O idioma funciona de modo parecido, mas há apenas um idioma original por filme. Num exemplo pequeno com posições <code>[en, pt, outro]</code>, o idioma <code>en</code> vira <code>[1, 0, 0]</code>. Idiomas que aparecem em pelo menos 100 filmes de treino têm posição própria; os demais usam “outro”. O limite de 100 aqui conta <b>filmes por idioma</b>, não votos do filme.</p><p>A duração entra como <b>um número</b>. Aplicamos <code>log1p</code> para comprimir a escala e depois ajustamos usando média e desvio das durações transformadas do <b>treino</b>. Não há duração inventada nem coluna de ausência.</p><pre><code>minutos = frame.runtime.to_numpy(dtype=float)  # todos já positivos
duracao = (np.log1p(minutos) - media_treino) / desvio_treino
# Resultado: uma coluna numérica por filme.</code></pre><div class="flow"><span>3 data</span><i>+</i><span>{genre_count} gêneros</span><i>+</i><span>{lang_count} idiomas</span><i>+</i><span>1 duração</span><i>=</i><span>44 entradas</span></div><p>Aprender vocabulário e médias só no treino impede que a validação conte a resposta à preparação. A nota nunca entra nesses 44 números.</p></section>
<section id="treino"><span class="section-number">4 / O MLP</span><h2>Como medimos e corrigimos o erro?</h2><p>A rede tem três camadas internas de 32 neurônios, com ReLU, e uma saída. Para cada filme, produz uma estimativa. Durante o treino, calculamos o <b>MSE</b>: média dos erros ao quadrado. Ele dá peso maior aos erros grandes e orienta a atualização dos pesos.</p><pre><code>previsao = model(x_lote) + media_notas_treino
erro = ((previsao - notas_lote) ** 2).mean()
erro.backward()
optimizer.step()</code></pre><h3>MAE: a conta com três filmes</h3><p>Imagine três filmes separados para conferir uma rede já treinada. Os números abaixo são inventados só para mostrar a conta. Para cada um, comparamos a previsão com a nota conhecida. O <b>erro absoluto</b> é a distância entre as duas notas: ignoramos se a rede chutou para cima ou para baixo.</p>{table(['Filme', 'Nota real', 'Previsão', 'Distância entre elas'], [('A', '7,0', '6,0', '1,0'), ('B', '8,0', '7,5', '0,5'), ('C', '5,0', '6,0', '1,0')])}<div class="formula">Somamos as distâncias: 1,0 + 0,5 + 1,0 = 2,5<br>Dividimos pelos 3 filmes: MAE = 2,5 ÷ 3 ≈ 0,83 ponto</div><p>A sigla vem de <b>erro absoluto médio</b>. “Absoluto” significa usar a distância sempre positiva. Se somássemos erros com sinal, uma previsão alta poderia cancelar uma baixa e fingir que a rede acertou. A conta no código é:</p><pre><code>erros = (previsoes - notas_reais).abs()  # distância de cada filme
mae = erros.mean()                       # média das distâncias</code></pre><h3>Para que serve saber esse número?</h3><p>Ele resume <b>quanto as previsões ficaram longe das notas reais, em média</b>. Na validação deste trabalho, calculamos essa distância nos <b>1.272 filmes</b> e dividimos por 1.272. Por exemplo, um MAE de 0,5271 significa que a distância média foi de cerca de meio ponto na escala de 0 a 10. Para decidir se um treino é melhor que outro, calculamos o MAE dos dois nos mesmos filmes e repetimos o treino com outras sementes.</p><div class="callout"><b>Como ler o nosso 0,5271</b><p>O MAE é calculado uma vez para cada treino. Repetimos o treino com as sementes 17, 29 e 43: os MAEs foram <b>{fmt_pairs(rec['values'])}</b>. A média desses três resultados é <b>{n(rec['mean'])}</b>. Portanto é uma média de três <em>MAEs de validação</em>, e cada MAE já é uma média dos erros dos 1.272 filmes.</p></div><p>O MAE <b>não diz que todo filme errou 0,53</b>: alguns podem ser previstos quase exatamente e outros podem errar vários pontos. Ele também não diz se a rede costuma prever alto ou baixo, porque essas direções foram descartadas. Olhar filmes individuais e comparar o mesmo conjunto continuam necessários.</p><p>Durante o treino usamos MSE, que eleva os erros ao quadrado para orientar a correção dos pesos. Para <b>avaliar e comunicar</b> o resultado usamos MAE, mais fácil de ler como distância média em pontos da escala de 0 a 10. <a href="../03_codigo/treino.py">Veja o cálculo completo em <code>treino.py</code></a> e a regra de exclusão em <a href="../03_codigo/duracao_completa.py"><code>duracao_completa.py</code></a>.</p></section>
{protocol_html}
<section id="teste"><span class="section-number">6 / RESULTADO</span><h2>E nos filmes posteriores?</h2><p>Depois de escolher a receita, calculamos o MAE nos filmes elegíveis de dois períodos posteriores. Em <b>2023–2025</b>, foram <b>{first_test['n']}</b> filmes e MAE <b>{n(first_test['mae_new'])}</b>. Em <b>janeiro–junho de 2026</b>, foram <b>385</b> filmes e MAE <b>{n(test_scores['absolute_error_new'])}</b>. O erro de 2026 foi maior, mas os filmes e o período são outros: isso não mede o efeito de um otimizador.</p><p>Exemplo escolhido pelo início da data, sem olhar o erro: <b>{html.escape(str(first.title))}</b> teve nota observada {n(first.vote_average, 2)}; a rede previu {n(first.prediction_new, 2)}, erro de {n(first.absolute_error_new, 2)} ponto. <a href="../../tmdb/{html.escape(str(first.source))}">CSV original</a>, linha {int(first.source_row)+2} contando o cabeçalho. Um exemplo ajuda a visualizar a conta; não representa sozinho todos os filmes. As <a href="../04_resultados/rodada_duracao_completa/predicoes_2023_2025_retrospectivo.csv">previsões por filme de 2023–2025</a> e as <a href="../04_resultados/rodada_duracao_completa/predicoes_2026_retrospectivo.csv">de 2026</a> permitem conferir o cálculo.</p><div class="callout warning"><b>Limite importante</b><p>Esses períodos já tinham sido examinados antes; os resultados atuais são <b>retrospectivos</b>, sem teste novo independente. Os CSVs foram coletados depois dos lançamentos e não guardam a data em que cada atributo ficou disponível. Nosso teste temporal simula o problema com dados históricos; não demonstra previsão real antes da estreia. A base também foi coletada por popularidade.</p></div></section>
<section id="defesa"><span class="section-number">7 / SUA FALA</span><h2>O que vale guardar para a apresentação?</h2><p>“Queremos prever a nota média dos filmes no TMDB. Mantivemos só filmes com duração informada e positiva, sem inventar minutos. Transformamos data, gêneros, idioma e duração em 44 números e treinamos um MLP. Na validação, a receita escolhida teve MAE médio {n(rec['mean'])} em três sementes. A base foi SGD sem momento, taxa constante {basic_lr}, MAE {n(sgd['mean'])}. Depois testamos os otimizadores pedidos e escolhemos AdamW constante, taxa {fixed_lr}, perto do menor MAE com uma regra mais simples. Em 2026, o erro foi {n(test_scores['absolute_error_new'])}, mas esse período já tinha sido consultado, então a comparação é retrospectiva.”</p><details><summary>Se o professor perguntar</summary><p><b>Por que excluir duração ausente?</b> Porque eram poucos filmes e a duração é uma entrada usada. Preferimos explicar uma regra única: só duração real e positiva.</p><p><b>Por que 10 votos?</b> Para evitar notas apoiadas em pouquíssimas avaliações; votos não entram na rede.</p><p><b>0,527 é bom?</b> É cerca de meio ponto de erro médio na validação. Para julgar, compare receitas nos mesmos filmes e conte a variação entre sementes.</p><p><b>AdamW venceu Muon?</b> Não demonstramos. A diferença entre as médias foi pequena diante da variação. Mantivemos AdamW constante pela simplicidade.</p><p><b>Por que MSE no treino e MAE no relatório?</b> O MSE pesa erros grandes na atualização; o MAE comunica a distância média em pontos de nota.</p></details><p><a href="../04_resultados/rodada_duracao_completa/resumo.json">Resumo numérico</a> · <a href="../04_resultados/experimentos.csv">Índice de execuções</a> · <a href="../02_apresentacao/apresentacao_desafio3.html">Slide e roteiro</a> · <a href="../05_entrega/desafio3.zip">Pacote atual</a>.</p><div class="footer"><p>Fontes: <a href="enunciado.pdf">enunciado do D3, pp. 1–3</a>, CSVs locais do TMDB, código e logs vinculados. As rodadas anteriores com substituição da duração continuam em <a href="../04_resultados/rodada_tratada/">histórico</a>. Prazo do enunciado: 14/10/2026 às 12h; arquivos locais não comprovam envio ao grupo.</p></div></section></main></div></body></html>'''
    (D3 / "01_estudo/guia_desafio3.html").write_text(guide, encoding="utf-8")
    slide = f'''<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>D3 — apresentação atual</title><link rel="stylesheet" href="{CSS}"></head><body class="presentation"><nav class="toolbar"><div class="links"><a href="../01_estudo/guia_desafio3.html">Guia</a><a href="slide.pdf">Slide PDF</a><a href="../04_resultados/painel.pdf">Painel</a><a href="#roteiro">Roteiro</a></div></nav><main class="sheet"><header class="sheet-header"><div><p class="eyebrow">Desafio 3 · GBC073</p><h1>Prever notas de filmes <span class="accent">sem inventar duração</span></h1></div><div class="authors">Matheus Dantas &amp; Vanessa Dias<br><small>TMDB · MLP · PyTorch</small></div></header><div class="cards"><div class="card"><h3>Filmes sem duração excluídos</h3><span class="metric">57 + 2</span><small>Treino + validação · duração precisa ser positiva</small></div><div class="card"><h3>MAE na validação</h3><span class="metric">{n(rec['mean'])}</span><small>AdamW constante · 44 entradas · 3 sementes</small></div><div class="card"><h3>2026, retrospectivo</h3><span class="metric">{n(test_scores['absolute_error_new'])}</span><small>385 filmes com duração válida · período já consultado</small></div></div><div class="slide-columns"><div class="slide-stack"><section class="card"><h3>1 / Dados e rede</h3><p>Data, gêneros, idioma e duração → <b>44 números</b> → MLP 32–32–32 → nota de 0 a 10.</p><p><b>Sem média/mediana de duração:</b> se faltar ou for ≤0, o filme sai. 35.470 treino; 1.272 validação.</p></section><section class="card"><h3>2 / Comparação obrigatória</h3><p>SGD com momento, Nesterov, Adam, AdamW e Muon. ≥5 taxas por otimizador, 4 esquemas para 2 finalistas, 3 combinações × 3 sementes. Busca: 800 passos; confirmação: 2.400.</p><pre><code>erro = ((previsao - nota) ** 2).mean()
erro.backward()
optimizer.step()</code></pre></section></div><div class="slide-stack"><section class="card"><h3>3 / Resultado na validação</h3><p>SGD básico, taxa {basic_lr} constante (base): <b>{n(sgd['mean'])}</b>.<br>Receita escolhida, AdamW constante: <b>{n(rec['mean'])}</b>.<br>Muon na confirmação: <b>{n(best['mean'])}</b>. Todos com os mesmos 1.272 filmes e três sementes.</p><p>MAE = soma das distâncias entre previsão e nota ÷ número de filmes. Menor é melhor.</p></section><section class="card recipe"><h3>4 / Escolha simples e defensável</h3><p>Muon teve menor média: <b>{n(best['mean'])}</b>. A diferença para AdamW constante foi pequena diante da variação pareada. Escolhemos <b>AdamW constante</b>, taxa {fixed_lr}, sem alegar vitória estatística.</p><p>Em 2026, o MAE foi {n(test_scores['absolute_error_new'])} nos 385 filmes elegíveis. <b>É uma avaliação retrospectiva.</b></p></section></div></div><div class="diagnosis"><strong>SINAIS REGISTRADOS</strong> · Perda, gradiente, tamanho dos pesos, taxa e medidas por camada no <a href="../04_resultados/painel.pdf">painel PDF</a>. O controle com taxa 1 gerou salto no erro.</div><div class="test-banner"><div><strong>CONCLUSÃO</strong><br>Com filmes de duração válida, o AdamW constante teve MAE {n(rec['mean'])} na validação. Não há teste novo independente de desempenho futuro.</div><div class="test-numbers">{n(rec['mean'])}<small>MAE · validação</small></div></div><div class="slide-bottom"><span>Avaliação de 2026 rotulada retrospectiva.</span><span>{run_count} registros nesta rodada · logs reproduzíveis</span></div></main><section class="speaker-notes" id="roteiro"><h2>Roteiro de cerca de três minutos</h2><ol><li><b>Problema:</b> prever a nota média TMDB, de 0 a 10, a partir de quatro grupos de características. MAE soma as distâncias entre previsão e nota real e divide pelo número de filmes; por isso é um erro médio em pontos.</li><li><b>Dados:</b> mantivemos apenas filmes com duração positiva. Saíram 57 do treino e 2 da validação. Não usamos uma duração inventada.</li><li><b>Rede:</b> transformamos cada filme em 44 números e passamos pelo MLP de três camadas de 32 neurônios.</li><li><b>Protocolo:</b> comparamos os cinco otimizadores, taxas, quatro esquemas de variação da taxa para AdamW e Muon e três sementes na confirmação. Partimos da base com SGD sem momento e taxa constante {basic_lr}, escolhida entre cinco taxas por 800 passos; depois aplicamos as comparações exigidas pelo desafio.</li><li><b>Resultado:</b> na mesma validação, o SGD básico teve MAE médio {n(sgd['mean'])}; o AdamW constante, {n(rec['mean'])}; e Muon, {n(best['mean'])}. A diferença entre Muon e AdamW foi pequena diante da variação, então mantivemos o AdamW mais simples.</li><li><b>Limite:</b> no grupo de 385 filmes de 2026, o MAE atual foi {n(test_scores['absolute_error_new'])}. Esse teste já era conhecido; não serve como confirmação independente.</li></ol><p><a href="../01_estudo/guia_desafio3.html">O guia explica cada passo</a>. Evidência: <a href="../04_resultados/rodada_duracao_completa/resumo.json">resumo</a>, <a href="../04_resultados/rodada_duracao_completa/protocolo_final/experimentos.csv">execuções</a> e <a href="../04_resultados/painel.pdf">gráficos</a>. Formato do slide: enunciado, p. 3.</p></section></body></html>'''
    (D3 / "02_apresentacao/apresentacao_desafio3.html").write_text(slide, encoding="utf-8")
    plot()
    import sys
    sys.path.insert(0, str(D3 / "_apoio"))
    from gerar_materiais import export_pdf
    export_pdf()
    print("Guia, apresentação, painel e slide atualizados a partir da nova rodada.")


if __name__ == "__main__":
    generate()
