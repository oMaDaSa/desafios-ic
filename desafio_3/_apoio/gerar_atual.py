"""Gera guia, slide e painel atuais exclusivamente dos registros da rodada sem imputação."""
from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

D3 = Path(__file__).resolve().parent.parent
OUT = D3 / "04_resultados/rodada_duracao_completa"
FINAL = OUT / "protocolo_final"
CSS = "../_apoio/recursos/estilo.css"


def highlight_code_blocks(document):
    """Adiciona cores estáticas aos blocos Python, inclusive no PDF gerado."""
    formatter = HtmlFormatter(nowrap=True, classprefix="py-")
    lexer = PythonLexer()

    def render(match):
        code = html.unescape(match.group(1))
        colored = highlight(code, lexer, formatter).rstrip("\n")
        return f'<pre><code class="language-python code-python">{colored}</code></pre>'

    return re.sub(r"<pre><code>(.*?)</code></pre>", render, document, flags=re.S)


def render_template(name, values):
    document = (D3 / "_apoio/recursos" / name).read_text(encoding="utf-8")
    for key, value in values.items():
        document = document.replace("{{" + key + "}}", html.escape(str(value)))
    if re.search(r"\{\{[A-Z0-9_]+\}\}", document):
        raise ValueError(f"Campo não preenchido em {name}")
    document = highlight_code_blocks(document)
    if name in ("apresentacao_template.html", "roteiro_template.html"):
        # Slide e roteiro mantêm o estilo mesmo se copiados para outra pasta.
        stylesheets = ["estilo.css", "python.css", "apresentacao.css"]
        if name == "roteiro_template.html":
            stylesheets.append("roteiro.css")
        for stylesheet in stylesheets:
            css = (D3 / "_apoio/recursos" / stylesheet).read_text(encoding="utf-8")
            document = document.replace(
                f'<link rel="stylesheet" href="../_apoio/recursos/{stylesheet}">',
                f'<style>\n{css}\n</style>',
            )
    return document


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
    selected = read(OUT / "finalista_muon/resumo.json")["chosen_finalist"]
    runs = pd.read_csv(FINAL / "experimentos.csv")
    chosen = pd.read_csv(FINAL / "logs" / selected["run_ids"][0] / "curvas.csv")
    basic = pd.read_csv(FINAL / "logs/sgd_plain_base_s17/curvas.csv")
    basic_layers = pd.read_csv(FINAL / "logs/sgd_plain_base_s17/camadas_replay.csv")
    basic = basic.merge(basic_layers, on="step", validate="one_to_one")
    adamw = pd.read_csv(FINAL / "logs" / summary["protocol_auto_selected"]["run_ids"][0] / "curvas.csv")
    stress = pd.read_csv(FINAL / "logs/diagnostico_adam_lr1_s17/curvas.csv")
    fig, axes = plt.subplots(4, 1, figsize=(11.7, 8.3), sharex=True)
    labels = [("val_mse", "Erro quadrático na validação"), ("grad_global", "Gradiente total"),
              ("theta_global", "Tamanho dos pesos"), ("lr", "Taxa de aprendizado")]
    for ax, (column, label) in zip(axes, labels):
        for data, name, color in [(basic, "SGD básico", "#9b6b34"), (chosen, "Muon escolhido", "#32943e"),
                                  (adamw, "AdamW finalista", "#087aa2")]:
            ax.plot(data.step, data[column], label=name, color=color, linewidth=1.5)
            if column == "val_mse":
                ax.plot(data.step, data.train_batch_mse, color=color, linestyle="--", alpha=.55, linewidth=1)
        ax.set_ylabel(label)
        ax.grid(alpha=.25)
    axes[0].set_title("Perda: validação (cheia) e lote de treino (tracejada)")
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Passos de treino")
    fig.suptitle("Desafio 3 — sinais do treino sem duração ausente", fontsize=16)
    fig.text(.08, .015,
             "Leitura: a perda deve cair; a linha tracejada é o lote e oscila mais. Gradiente e pesos mostram magnitudes; a taxa mostra o tamanho programado do passo.",
             ha="left", va="bottom", fontsize=8, wrap=True)
    fig.tight_layout(rect=(0, .06, 1, .96))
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
        fig.text(.08, .015,
                 "Cada cor é uma camada. Norma do gradiente e dos pesos: tamanho dos valores; atualização/pesos: quanto a camada mudou em relação ao que já tinha.",
                 ha="left", va="bottom", fontsize=8, wrap=True)
        fig.tight_layout(rect=(0, .06, 1, .95)); pdf.savefig(fig); plt.close(fig)
        fig, axes = plt.subplots(4, 1, figsize=(11.7, 8.3), sharex=True)
        for ax, layer in zip(axes, ("hidden1", "hidden2", "hidden3", "head")):
            ax.plot(basic.step, basic[f"rho_{layer}"], label="SGD básico", color="#9b6b34")
            ax.plot(chosen.step, chosen[f"rho_{layer}"], label="Muon escolhido", color="#32943e")
            ax.plot(adamw.step, adamw[f"rho_{layer}"], label="AdamW finalista", color="#087aa2")
            ax.set_ylabel(layer); ax.grid(alpha=.25)
        axes[0].legend(loc="upper right")
        axes[-1].set_xlabel("Passos de treino")
        fig.suptitle("Razão de atualização por camada — SGD e finalistas, semente 17", fontsize=16)
        fig.text(.08, .015,
                 "Razão alta = mudança grande em relação aos pesos da camada; razão baixa = mudança pequena. Compare as curvas com cautela: cada receita também usa uma taxa própria.",
                 ha="left", va="bottom", fontsize=8, wrap=True)
        fig.tight_layout(rect=(0, .06, 1, .95)); pdf.savefig(fig); plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(11.7, 8.3))
        lr = runs.query("phase == 'lr' and status == 'complete'")
        for optimizer, part in lr.groupby("optimizer"):
            axes[0].plot(part.lr, part.val_mae, "o-", label=optimizer)
        axes[0].set_xscale("log"); axes[0].set_xlabel("Taxa testada"); axes[0].set_ylabel("MAE na validação")
        axes[0].set_title("Busca de taxas: 800 passos"); axes[0].legend(); axes[0].grid(alpha=.25)
        comp = summary["comparisons"]
        names = ["SGD básico", "Muon + aquec.", "Muon cosseno", "AdamW + aquec."]
        means = [sgd["mean"]] + [x["mean"] for x in read(FINAL / "receita_congelada.json")["confirmation"]]
        stds = [sgd["std"]] + [x["std"] for x in read(FINAL / "receita_congelada.json")["confirmation"]]
        axes[1].errorbar(means, names, xerr=stds, fmt="o", capsize=4)
        axes[1].set_xlabel("MAE médio ± desvio entre sementes")
        axes[1].set_title("Confirmação dos três finalistas: 2.400 passos")
        axes[1].grid(axis="x", alpha=.25)
        fig.suptitle("Busca e confirmação: mesma validação de 1.272 filmes", fontsize=16)
        fig.text(.08, .015,
                 "Esquerda: triagem de taxas após 800 passos. Direita: média ± desvio em três sementes após 2.400 passos; menor MAE é melhor, e barras sobrepostas indicam resultados próximos.",
                 ha="left", va="bottom", fontsize=8, wrap=True)
        fig.tight_layout(rect=(0, .06, 1, .95)); pdf.savefig(fig); plt.close(fig)
        fig, axes = plt.subplots(5, 1, figsize=(11.7, 8.3), sharex=True)
        for ax, column, label in zip(axes,
            ["val_mse", "grad_global", "theta_global", "rho_global", "lr"],
            ["Perda na validação", "Gradiente total", "Tamanho dos pesos", "Atualização / pesos", "Taxa"]):
            ax.plot(stress.step, stress[column], color="#a33636")
            ax.set_ylabel(label); ax.grid(alpha=.25)
            if column == "val_mse":
                ax.plot(stress.step, stress.train_batch_mse, color="#a33636", linestyle="--", alpha=.65)
                ax.set_title("Perda: validação (cheia) e lote de treino (tracejada)")
        axes[-1].set_xlabel("Passos de treino")
        fig.suptitle("Diagnóstico: Adam com taxa 1,0", fontsize=16)
        fig.text(.08, .015,
                 "Este foi um teste de estresse, não candidato à seleção. O salto na perda e na razão de atualização indica que a taxa 1,0 produziu passos grandes demais.",
                 ha="left", va="bottom", fontsize=8, wrap=True)
        fig.tight_layout(rect=(0, .06, 1, .95)); pdf.savefig(fig); plt.close(fig)


def generate():
    s = read(OUT / "resumo.json")
    selection = read(OUT / "finalista_muon/resumo.json")
    sgd = read(FINAL / "sgd_plain_resumo.json")
    prep = read(FINAL / "dados/preprocessamento.json")
    runs = pd.read_csv(FINAL / "experimentos.csv")
    rec = selection["chosen_finalist"]
    test = selection["test_2026"]
    first_test = selection["test_2023_2025"]
    pred = pd.read_csv(OUT / "finalista_muon/predicoes_2026_retrospectivo.csv")
    first = pred.loc[pred.id.eq(pred.id.iloc[0])].iloc[0]
    chosen_lr = n(rec["lr"], 6)
    best = s["lowest_confirmation"]
    basic_gain = np.array(sgd["values"]) - np.array(rec["values"])
    basic_curve = pd.read_csv(FINAL / "logs/sgd_plain_base_s17/curvas.csv")
    basic_layers = pd.read_csv(FINAL / "logs/sgd_plain_base_s17/camadas_replay.csv")
    basic_curve = basic_curve.merge(basic_layers, on="step", validate="one_to_one")
    chosen_curve = pd.read_csv(FINAL / "logs" / rec["run_ids"][0] / "curvas.csv")
    adamw_curve = pd.read_csv(FINAL / "logs" / s["protocol_auto_selected"]["run_ids"][0] / "curvas.csv")
    stress_curve = pd.read_csv(FINAL / "logs/diagnostico_adam_lr1_s17/curvas.csv")
    at_step = lambda frame, step: frame.loc[frame.step.eq(step)].iloc[0]
    chosen_100, chosen_end = at_step(chosen_curve, 100), at_step(chosen_curve, 2400)
    adamw_100, adamw_end = at_step(adamw_curve, 100), at_step(adamw_curve, 2400)
    basic_end = at_step(basic_curve, 2400)
    stress_first, stress_20 = at_step(stress_curve, 1), at_step(stress_curve, 20)
    optimizer_names = {"sgd": "SGD com momento", "nesterov": "SGD com Nesterov",
                       "adam": "Adam", "adamw": "AdamW", "muon": "Muon + AdamW na saída"}
    schedule_names = {"constant": "Constante", "cosine": "Cosseno",
                      "warmup_cosine": "Aquecimento + cosseno", "step": "Degraus"}
    rate = lambda value: f"{value:.6g}".replace(".", ",")
    signals_table = table(["Sinal no passo 2.400, semente 17", "SGD básico", "Muon escolhido", "AdamW finalista"], [
        ("MSE na validação", n(basic_end.val_mse), n(chosen_end.val_mse), n(adamw_end.val_mse)),
        ("Norma do gradiente global", n(basic_end.grad_global), n(chosen_end.grad_global), n(adamw_end.grad_global)),
        ("Norma dos parâmetros global", n(basic_end.theta_global, 2), n(chosen_end.theta_global, 2), n(adamw_end.theta_global, 2)),
        ("Razão de atualização global", n(basic_end.rho_global, 6), n(chosen_end.rho_global, 6), n(adamw_end.rho_global, 6)),
        ("Taxa usada no passo", rate(basic_end.lr), rate(chosen_end.lr), rate(adamw_end.lr)),
    ])
    basic_lr = rate(sgd["lr_selected"])
    basic_trials = runs.loc[runs.phase.eq("sgd_plain_lr")].sort_values("lr")
    assert len(basic_trials) == 5
    assert set(basic_trials.schedule) == {"constant"}
    assert set(basic_trials.seed) == {17}
    assert set(basic_trials.steps) == {800}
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
<p><b>Ponto de partida:</b> SGD sem momento e taxa constante corrige os pesos na direção indicada pelo gradiente de cada lote. Ele serve como referência para avaliar o que as outras regras acrescentam.</p>
<h3 id="taxas-sgd">A busca da taxa para o SGD básico</h3><p>Com a semente 17 e 800 passos, testamos cinco taxas constantes nos mesmos 1.272 filmes de validação. O menor MAE foi <b>{n(basic_winner.val_mae)}</b>, na taxa <b>{basic_lr}</b>.</p>
{basic_table}
<p>Treinamos a taxa escolhida novamente por <b>2.400 passos</b> nas sementes 17, 29 e 43. Os MAEs foram <b>{fmt_pairs(sgd['values'])}</b>, média <b>{n(sgd['mean'])}</b>. A diferença entre o MAE de 800 passos e os resultados de 2.400 passos vem também do tempo de treino; compare opções dentro da mesma etapa.</p>
<p>O <a href="enunciado.pdf#page=2">enunciado, p. 2</a>, pede uma busca em etapas. A <b>taxa de aprendizado</b> controla o tamanho dos ajustes. Um <b>esquema de taxa</b> (<i>learning rate schedule</i>) define como ela muda durante o treino. Primeiro buscamos a taxa de cada otimizador com o mesmo esquema; depois comparamos esquemas apenas nos finalistas. No código, <code>schedule_factor()</code> calcula a taxa de cada passo.</p>
<ol><li><b>Buscar taxas:</b> cinco configurações do protocolo, pelo menos cinco taxas cada, uma semente e 800 passos. O esquema fica igual para todos: aquecimento + cosseno.</li><li><b>Comparar esquemas:</b> pegamos os dois melhores da busca curta, AdamW e Muon, mantemos a taxa escolhida para cada um e testamos quatro esquemas.</li><li><b>Confirmar:</b> as três combinações com menor MAE na etapa curta são treinadas por 2.400 passos, com as sementes 17, 29 e 43.</li><li><b>Comparar com a base:</b> colocamos o SGD sem momento e a receita escolhida na mesma validação, com 2.400 passos e as três sementes.</li></ol>
<p>Em todas as comparações desta rodada, a rede tem as mesmas 44 entradas e três camadas de 32 neurônios; o lote tem 128 filmes; a validação tem os mesmos 1.272 filmes. Dentro de uma etapa, todos recebem o mesmo número de passos. Medimos o MAE no <b>último passo</b>; quanto menor, melhor. As cinco configurações exigidas são <b>duas variantes de SGD</b> (com momento e Nesterov), <b>Adam, AdamW e Muon</b> (com AdamW na saída). O SGD sem momento é a base adicional.</p>
<p>A mediana das notas do treino é outra referência: um palpite fixo, sem rede.</p>
<h3 id="instrumentacao">O que significa registrar os sinais a cada k passos?</h3>
<p>Na <a href="enunciado.pdf#page=1">página 1 do enunciado</a>, <b>k</b> é o intervalo entre registros, permitido de 10 a 50 passos. Usamos <b>k = 20</b>: salvamos os passos 1, 20, 40, 60… e o último. Isso dá <b>41 registros</b> em um treino de 800 passos e <b>121</b> em um de 2.400. Um passo atualiza os pesos com um lote de 128 filmes; não são 20 épocas nem 20 treinos completos.</p>
{table(['Sinal pedido', 'O que guardamos', 'Como ler'], [
    ('Perda', '<code>train_batch_mse</code> no lote e <code>val_mse</code> nos 1.272 filmes, a cada registro', 'Mostra se o erro cai, para de cair ou dá saltos. A perda é um número da rede inteira; não há uma perda separada produzida por cada camada.'),
    ('Norma do gradiente', '<code>grad_global</code> e <code>grad_hidden1/2/3</code>, <code>grad_head</code>, antes do corte de gradiente', 'Mede o tamanho das indicações de ajuste. Um pico pode acompanhar um salto na perda.'),
    ('Norma dos parâmetros', '<code>theta_global</code> e <code>theta_hidden1/2/3</code>, <code>theta_head</code>, antes da atualização', 'Mede o tamanho dos pesos e vieses em conjunto ou em cada camada.'),
    ('Razão de atualização', '<code>rho_global</code> e <code>rho_hidden1/2/3</code>, <code>rho_head</code>, depois da atualização', 'É o tamanho da mudança dividido pelo tamanho anterior dos parâmetros; revela se uma camada quase não muda ou muda demais.'),
    ('Taxa efetiva', '<code>lr</code> em cada registro; no Muon também <code>lr_aux</code> para a parte AdamW', 'Permite conferir a regra que varia a taxa durante o treino.')])}
<p><b>Global</b> junta todos os parâmetros; <b>por camada</b> separa a primeira camada oculta (<code>hidden1</code>), uma do meio (<code>hidden2</code>), a última oculta (<code>hidden3</code>) e a saída (<code>head</code>). Veja o <a href="../04_resultados/rodada_duracao_completa/protocolo_final/logs/{rec['run_ids'][0]}/curvas.csv">CSV do Muon</a>, o <a href="../04_resultados/rodada_duracao_completa/protocolo_final/logs/sgd_plain_base_s17/camadas_replay.csv">complemento por camada do SGD</a> e o <a href="../04_resultados/painel.pdf">painel PDF</a>. Os sinais globais das três receitas e da tentativa instável estão alinhados pelo número do passo; o painel compara também as razões de atualização por camada.</p>
<div class="callout"><b>Como completamos os oito registros do SGD básico</b><p>Os arquivos originais <code>curvas.csv</code> tinham só os sinais globais. Repetimos cada treino com os mesmos dados, pesos iniciais, lotes e configuração; em cada um dos 41 ou 121 pontos, conferimos os valores globais contra o original com tolerância de 10⁻¹². Só então salvamos gradiente, norma dos parâmetros e razão de atualização por camada em <code>camadas_replay.csv</code>, junto com um <a href="../04_resultados/rodada_duracao_completa/protocolo_final/logs/sgd_plain_base_s17/camadas_replay.json">comprovante da comparação</a>. Os originais permanecem intactos; as medidas por camada do SGD são de uma <b>repetição verificada</b>, não do registro inicial.</p></div>
<h3>O que os sinais mostraram nos nossos treinos?</h3><p>A tabela lê o <b>último registro da semente 17</b>, com 2.400 passos e os mesmos filmes. É um retrato das curvas, não substitui a comparação de MAE nas três sementes.</p>
{signals_table}
<p>A perda de validação caiu nas três receitas: no passo 2.400, seus MSEs ficaram entre {n(min(basic_end.val_mse, chosen_end.val_mse, adamw_end.val_mse))} e {n(max(basic_end.val_mse, chosen_end.val_mse, adamw_end.val_mse))}. Os gradientes finais continuam diferentes de zero; as curvas não indicam que o SGD tenha parado de aprender cedo. A norma dos parâmetros terminou menor no SGD ({n(basic_end.theta_global, 2)}) e maior no Muon ({n(chosen_end.theta_global, 2)}), mas isso, sozinho, não classifica a qualidade das previsões: resulta da combinação de taxa, regra de atualização e redução dos pesos.</p>
<p>Na base SGD, as razões de atualização das camadas ocultas no passo final foram <b>{n(basic_end.rho_hidden1, 6)} / {n(basic_end.rho_hidden2, 6)} / {n(basic_end.rho_hidden3, 6)}</b>. Nenhuma ficou praticamente parada. No Muon, a razão global terminou em <b>{n(chosen_end.rho_global, 6)}</b> porque o esquema reduziu a taxa no fim; o gradiente ainda era {n(chosen_end.grad_global)}. Portanto, uma atualização pequena no fim não significa, por si, gradiente desaparecido.</p>
<p><b>Um diagnóstico que sai dos sinais:</b> na tentativa Adam com taxa 1,0, a razão de atualização global no passo 1 foi <b>{n(stress_first.rho_global)}</b>: a mudança dos parâmetros foi mais de quatro vezes o tamanho anterior deles. O MSE de validação nesse mesmo registro saltou para <b>{n(stress_first.val_mse, 0)}</b>, e a norma dos parâmetros passou de {n(stress_first.theta_global, 2)} antes do primeiro passo para {n(stress_20.theta_global, 2)} antes do passo 20. É um sinal claro de passo grande demais. <a href="../04_resultados/rodada_duracao_completa/protocolo_final/logs/diagnostico_adam_lr1_s17/curvas.csv">Veja as linhas da tentativa</a> no painel e no CSV.</p>
<p><b>Muon contra AdamW por camada:</b> na segunda camada oculta, no passo 100, a razão de atualização foi <b>{n(chosen_100.rho_hidden2)}</b> com Muon e <b>{n(adamw_100.rho_hidden2)}</b> com AdamW, ambos com aquecimento + cosseno. No passo 2.400, foram <b>{n(chosen_end.rho_hidden2, 6)}</b> e <b>{n(adamw_end.rho_hidden2, 6)}</b>. As receitas mudaram essa camada em ritmos diferentes. Como as taxas e os otimizadores também diferem, essa comparação não isola apenas o efeito do otimizador.</p>
<h3 id="otimizadores">Antes da tabela: o que cada otimizador faz?</h3>
<p>O <code>erro.backward()</code> calcula o <b>gradiente</b>: para cada peso da rede, um número que indica como o erro mudaria se aquele peso aumentasse um pouco. Se o gradiente de um peso é positivo, diminuir esse peso tende a diminuir o erro. O otimizador recebe esses gradientes e decide <b>o tamanho e a direção do passo</b> que muda os pesos. Todos os testes abaixo usam a mesma MLP e calculam o mesmo erro quadrático; mudamos a regra de atualização.</p>
<div class="formula">Exemplo de um único peso, sem os ajustes extras: peso = 2; gradiente = +0,4; taxa = 0,1.<br>Passo simples: novo peso = 2 − 0,1 × 0,4 = 1,96.</div>
<p>“SGD” usa amostras de filmes em vez de calcular o gradiente dos 35.470 filmes a cada passo. As contas resumidas a seguir mostram a ideia; no código também limitamos gradientes muito grandes e aplicamos redução dos pesos. O número 0,9 ou 0,95 abaixo diz quanto do movimento anterior fica guardado.</p>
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
<h3>4. Qual finalista escolhemos?</h3><p>Entre as três combinações confirmadas, o <b>Muon com aquecimento + cosseno</b>, taxa {chosen_lr}, teve o menor MAE médio: <b>{n(rec['mean'])} ± {n(rec['std'])}</b>. A escolha aqui é pela <b>menor média observada</b>, não por uma vantagem comprovada sobre as outras receitas: suas três sementes variaram bastante. A parte auxiliar AdamW do Muon usou taxa {rate(rec['aux_lr'])}.</p>
<h3>5. Receita escolhida versus base SGD</h3><p>Com os mesmos 2.400 passos e três sementes, o SGD básico teve MAE médio <b>{n(sgd['mean'])} ± {n(sgd['std'])}</b> e o Muon, <b>{n(rec['mean'])} ± {n(rec['std'])}</b>. A redução média foi <b>{n(basic_gain.mean())}</b> ponto, mas as diferenças por semente foram <b>{fmt_pairs(basic_gain)}</b>, com desvio pareado <b>{n(basic_gain.std(ddof=1))}</b>. Uma semente favoreceu o SGD; portanto, <b>não demonstramos vantagem consistente</b> nessas três repetições.</p>
<p>Arquivos da referência básica: <a href="../04_resultados/rodada_duracao_completa/protocolo_final/sgd_plain_resumo.json">resumo</a>, <a href="../03_codigo/sgd_referencia.py">código</a> e <a href="../04_resultados/rodada_duracao_completa/protocolo_final/logs/sgd_plain_base_s17/config.json">execução da semente 17</a>.</p>
<p>Veja o <a href="../03_codigo/protocolo.py">código do protocolo</a>, o <a href="../04_resultados/experimentos.csv">índice integral de execuções</a>, as <a href="../04_resultados/rodada_duracao_completa/protocolo_final/selecao_taxas.json">taxas selecionadas</a>, os <a href="../04_resultados/rodada_duracao_completa/protocolo_final/candidatos.json">três candidatos</a> e o <a href="../04_resultados/rodada_duracao_completa/finalista_muon/resumo.json">registro da escolha para esta apresentação</a>. O painel reúne as curvas de perda, gradiente, pesos e taxa.</p></section>'''
    test_scores = test["mae"]
    run_count = sum(len(pd.read_csv(p)) for p in [OUT / "controle_43/experimentos.csv", FINAL / "experimentos.csv"])
    genre_count = len(prep["genres"]) + 2
    lang_count = len(prep["languages_min100_train"]) + 1
    assert genre_count + lang_count + 4 == 44
    guide = f'''<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Desafio 3 — guia atual</title><link rel="stylesheet" href="{CSS}"></head><body>
<header class="hero"><p class="eyebrow">GBC073 · Desafio 3 · Matheus e Vanessa</p><h1>Prever notas de filmes, <span class="accent">do começo</span></h1><p class="lead">Agora só usamos filmes que têm duração válida. Você conhece MLP; o resto está explicado na ordem em que acontece.</p><div class="links"><a class="button primary" href="#problema">Começar</a><a class="button" href="../02_apresentacao/apresentacao_desafio3.html">Ver apresentação</a><a class="button" href="../04_resultados/painel.pdf">Painel PDF</a></div></header>
<div class="study-layout"><nav class="toc"><strong>Nesta ordem</strong><a href="#problema">1. O problema</a><a href="#dados">2. Os filmes</a><a href="#entradas">3. Entradas da rede</a><a href="#treino">4. Treino e erro</a><a href="#experimentos">5. Comparações</a><a href="#otimizadores">↳ O que faz cada otimizador</a><a href="#teste">6. Resultado e limite</a><a href="#defesa">7. Para apresentar</a></nav><main class="study-content">
<section id="problema"><span class="section-number">1 / O PROBLEMA</span><h2>O que queremos prever?</h2><p>Queremos estimar a <b>nota média no TMDB</b> de um filme, um número de 0 a 10. A resposta conhecida no CSV chama-se <code>vote_average</code>. Uma previsão de 6,4 para um filme cuja nota observada é 7,0 erra 0,6 ponto.</p><div class="flow"><span>Data + gêneros + idioma + duração</span><i>→</i><span>MLP</span><i>→</i><span>Nota estimada</span></div><p>É um problema de <b>regressão</b>, porque a saída é um número. A base é do TMDB; <code>imdb_id</code> é só um identificador, não uma nota do IMDb.</p><p>Antes do D3, os desafios usavam dados do professor. O primeiro modelo de filmes surgiu aqui. A <b>base de comparação do MLP</b> é SGD sem momento e taxa constante {rate(sgd['lr_selected'])}, com MAE médio {n(sgd['mean'])} após 2.400 passos em três sementes. Comparamos as outras formas de treino com essa referência nos mesmos filmes. A <a href="#taxas-sgd">busca dessa taxa</a> aparece na seção de experimentos.</p></section>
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
mae = erros.mean()                       # média das distâncias</code></pre><h3>Para que serve saber esse número?</h3><p>Ele resume <b>quanto as previsões ficaram longe das notas reais, em média</b>. Na validação deste trabalho, calculamos essa distância nos <b>1.272 filmes</b> e dividimos por 1.272. Por exemplo, um MAE de 0,5245 significa que a distância média foi de cerca de meio ponto na escala de 0 a 10. Para decidir se um treino é melhor que outro, calculamos o MAE dos dois nos mesmos filmes e repetimos o treino com outras sementes.</p><div class="callout"><b>Como ler o MAE da receita escolhida</b><p>O MAE é calculado uma vez para cada treino. Repetimos o treino com as sementes 17, 29 e 43: os MAEs foram <b>{fmt_pairs(rec['values'])}</b>. A média desses três resultados é <b>{n(rec['mean'])}</b>. Portanto é uma média de três <em>MAEs de validação</em>, e cada MAE já é uma média dos erros dos 1.272 filmes.</p></div><p>O MAE <b>não diz que todo filme errou esse mesmo valor</b>: alguns podem ser previstos quase exatamente e outros podem errar vários pontos. Ele também não diz se a rede costuma prever alto ou baixo, porque essas direções foram descartadas. Olhar filmes individuais e comparar o mesmo conjunto continuam necessários.</p><p>Durante o treino usamos MSE, que eleva os erros ao quadrado para orientar a correção dos pesos. Para <b>avaliar e comunicar</b> o resultado usamos MAE, mais fácil de ler como distância média em pontos da escala de 0 a 10. <a href="../03_codigo/treino.py">Veja o cálculo completo em <code>treino.py</code></a> e a regra de exclusão em <a href="../03_codigo/duracao_completa.py"><code>duracao_completa.py</code></a>.</p></section>
{protocol_html}
<section id="teste"><span class="section-number">6 / RESULTADO</span><h2>E nos filmes posteriores?</h2><p>Com o checkpoint do Muon da semente 17, calculamos o MAE nos filmes elegíveis de dois períodos posteriores. Em <b>2023–2025</b>, foram <b>{first_test['n']}</b> filmes e MAE <b>{n(first_test['mae_new'])}</b>. Em <b>janeiro–junho de 2026</b>, foram <b>385</b> filmes e MAE <b>{n(test_scores['absolute_error_new'])}</b>. O erro de 2026 foi maior, mas os filmes e o período são outros: isso não mede o efeito de um otimizador.</p><p>Exemplo escolhido pelo início da data, sem olhar o erro: <b>{html.escape(str(first.title))}</b> teve nota observada {n(first.vote_average, 2)}; a rede previu {n(first.prediction_new, 2)}, erro de {n(first.absolute_error_new, 2)} ponto. <a href="../../tmdb/{html.escape(str(first.source))}">CSV original</a>, linha {int(first.source_row)+2} contando o cabeçalho. Um exemplo ajuda a visualizar a conta; não representa sozinho todos os filmes. As <a href="../04_resultados/rodada_duracao_completa/finalista_muon/predicoes_2023_2025_retrospectivo.csv">previsões por filme de 2023–2025</a> e as <a href="../04_resultados/rodada_duracao_completa/finalista_muon/predicoes_2026_retrospectivo.csv">de 2026</a> permitem conferir o cálculo.</p><div class="callout warning"><b>Limite importante</b><p>Esses períodos já tinham sido examinados antes; os resultados atuais são <b>retrospectivos</b>, sem teste novo independente. Os CSVs foram coletados depois dos lançamentos e não guardam a data em que cada atributo ficou disponível. Nosso teste temporal simula o problema com dados históricos; não demonstra previsão real antes da estreia. A base também foi coletada por popularidade.</p></div></section>
<section id="defesa"><span class="section-number">7 / SUA FALA</span><h2>O que vale guardar para a apresentação?</h2><p>“Queremos prever a nota média dos filmes no TMDB. Mantivemos só filmes com duração informada e positiva, sem inventar minutos. Transformamos data, gêneros, idioma e duração em 44 números e treinamos um MLP. A base foi SGD sem momento, taxa constante {basic_lr}, MAE médio {n(sgd['mean'])}. Testamos os otimizadores pedidos, escolhemos taxas, comparamos quatro esquemas para AdamW e Muon e confirmamos três combinações. Muon com aquecimento + cosseno teve a menor média, {n(rec['mean'])}, em três sementes. Em 2026, o MAE retrospectivo foi {n(test_scores['absolute_error_new'])}.”</p><details><summary>Se o professor perguntar</summary><p><b>Por que excluir duração ausente?</b> Porque eram poucos filmes e a duração é uma entrada usada. Preferimos explicar uma regra única: só duração real e positiva.</p><p><b>Por que 10 votos?</b> Para evitar notas apoiadas em pouquíssimas avaliações; votos não entram na rede.</p><p><b>Muon venceu SGD?</b> Teve média menor, mas uma das três sementes favoreceu SGD; não demonstramos vantagem consistente.</p><p><b>Por que MSE no treino e MAE no relatório?</b> O MSE pesa erros grandes na atualização; o MAE comunica a distância média em pontos de nota.</p></details><p><a href="../04_resultados/rodada_duracao_completa/finalista_muon/resumo.json">Resumo da escolha</a> · <a href="../04_resultados/experimentos.csv">Índice de execuções</a> · <a href="../02_apresentacao/apresentacao_desafio3.html">Slide e roteiro</a> · <a href="../05_entrega/desafio3.zip">Pacote atual</a>.</p><div class="footer"><p>Fontes: <a href="enunciado.pdf">enunciado do D3, pp. 1–3</a>, CSVs locais do TMDB, código e logs vinculados. As rodadas anteriores com substituição da duração continuam em <a href="../04_resultados/rodada_tratada/">histórico</a>. Prazo do enunciado: 14/10/2026 às 12h; arquivos locais não comprovam envio ao grupo.</p></div></section></main></div></body></html>'''
    guide = guide.replace(
        "</head>",
        '<link rel="stylesheet" href="../_apoio/recursos/python.css"></head>',
        1,
    )
    (D3 / "01_estudo/guia_desafio3.html").write_text(
        highlight_code_blocks(guide), encoding="utf-8"
    )
    generate_presentation()
    plot()
    from gerar_materiais import export_pdf
    export_pdf()
    print("Guia, apresentação, painel e slide atualizados a partir da nova rodada.")


def generate_presentation(*, only_script=False):
    """Atualiza só o slide e o roteiro, sem reescrever guia, painel ou resultados."""
    s = read(OUT / "resumo.json")
    selection = read(OUT / "finalista_muon/resumo.json")
    rec = selection["chosen_finalist"]
    sgd = read(FINAL / "sgd_plain_resumo.json")
    prep = read(FINAL / "dados/preprocessamento.json")
    audit = read(FINAL / "dados/auditoria.json")
    curve = pd.read_csv(FINAL / "logs" / rec["run_ids"][0] / "curvas.csv")
    peak = curve.loc[curve.step.eq(240)].iloc[0]
    end = curve.loc[curve.step.eq(2400)].iloc[0]
    confirmation = read(FINAL / "receita_congelada.json")["confirmation"]
    genre_count = len(prep["genres"]) + 2
    lang_count = len(prep["languages_min100_train"]) + 1
    assert genre_count + lang_count + 4 == len(prep["feature_names"]) == 44
    muon_cosine = next(item for item in confirmation
                       if item["optimizer"] == "muon" and item["schedule"] == "cosine")
    values = {
        "TRAIN_YEARS": audit["splits"]["train"]["date_min"][:4] + "–" + audit["splits"]["train"]["date_max"][:4],
        "VAL_YEARS": audit["splits"]["val"]["date_min"][:4] + "–" + audit["splits"]["val"]["date_max"][:4],
        "SGD_LR": f"{sgd['lr_selected']:.6g}".replace(".", ","),
        "SGD_MAE": n(sgd["mean"]),
        "MUON_MAE": n(rec["mean"]),
        "MUON_COS_MAE": n(muon_cosine["mean"]),
        "ADAMW_MAE": n(s["protocol_auto_selected"]["mean"]),
        "MUON_LR": n(rec["lr"], 6),
        "AUX_LR": f"{rec['aux_lr']:.6g}".replace(".", ","),
        "TEST_MAE": n(selection["test_2026"]["mae"]["absolute_error_new"]),
        "EVAL_MAE": n(selection["test_2023_2025"]["mae_new"]),
        "EVAL_N": f"{selection['test_2023_2025']['n']:,}".replace(",", "."),
        "TEST_N": f"{selection['test_2026']['n']:,}".replace(",", "."),
        "TOTAL_N": f"{audit['splits']['train']['n'] + audit['splits']['val']['n'] + selection['test_2023_2025']['n'] + selection['test_2026']['n']:,}".replace(",", "."),
        "GENRE_KNOWN": len(prep["genres"]),
        "LANG_KNOWN": len(prep["languages_min100_train"]),
        "GENRE_COUNT": genre_count,
        "LANG_COUNT": lang_count,
        "GAIN_MEAN": n(selection["paired_gain_mean"]),
        "GAIN_STD": n(selection["paired_gain_std"]),
        "MUON_LR_CODE": f"{rec['lr']:.4g}",
        "AUX_LR_CODE": f"{rec['aux_lr']:.4g}",
        "SIGNAL_LR_PEAK": n(peak.lr, 6),
        "SIGNAL_LR_END": n(end.lr, 6),
        "SIGNAL_GRAD_PEAK": n(peak.grad_global),
        "SIGNAL_GRAD_END": n(end.grad_global),
        "SIGNAL_RHO_PEAK": n(peak.rho_global, 6),
        "SIGNAL_RHO_END": n(end.rho_global, 6),
    }
    for seed, base_mae, muon_mae in zip(sgd["seeds"], sgd["values"], rec["values"], strict=True):
        values[f"SGD_S{seed}"] = n(base_mae)
        values[f"MUON_S{seed}"] = n(muon_mae)
        values[f"GAIN_S{seed}"] = n(base_mae - muon_mae)
    if not only_script:
        (D3 / "02_apresentacao/apresentacao_desafio3.html").write_text(
            render_template("apresentacao_template.html", values), encoding="utf-8"
        )
    (D3 / "02_apresentacao/roteiro_desafio3.html").write_text(
        render_template("roteiro_template.html", values), encoding="utf-8"
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--apresentacao", action="store_true",
                       help="Atualiza apenas apresentação, roteiro e slide.pdf")
    scope.add_argument("--roteiro", action="store_true",
                       help="Atualiza apenas o roteiro de fala, sem exportar o slide")
    args = parser.parse_args()
    if args.roteiro:
        generate_presentation(only_script=True)
        print("Roteiro em dupla atualizado a partir dos resultados salvos.")
    elif args.apresentacao:
        generate_presentation()
        from gerar_materiais import export_pdf
        export_pdf()
    else:
        generate()
