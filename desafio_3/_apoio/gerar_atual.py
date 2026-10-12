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
    selected = summary["recommended"]
    runs = pd.read_csv(FINAL / "experimentos.csv")
    chosen = pd.read_csv(FINAL / "logs" / selected["run_ids"][0] / "curvas.csv")
    baseline = pd.read_csv(FINAL / "logs/baseline_s17/curvas.csv")
    stress = pd.read_csv(FINAL / "logs/diagnostico_adam_lr1_s17/curvas.csv")
    fig, axes = plt.subplots(4, 1, figsize=(11.7, 8.3), sharex=True)
    labels = [("val_mse", "Erro quadrático na validação"), ("grad_global", "Gradiente total"),
              ("theta_global", "Tamanho dos pesos"), ("lr", "Taxa de aprendizado")]
    for ax, (column, label) in zip(axes, labels):
        for data, name, color in [(baseline, "Adam inicial", "#778899"), (chosen, "AdamW escolhido", "#087aa2")]:
            ax.plot(data.step, data[column], label=name, color=color, linewidth=1.5)
        ax.set_ylabel(label)
        ax.grid(alpha=.25)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Passos de treino")
    fig.suptitle("Desafio 3 — sinais do treino sem duração ausente", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(OUT / "sinais.svg", metadata={"Date": None})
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
        names = ["Adam inicial", "AdamW constante", "Muon + aquec.", "Muon cosseno", "AdamW + aquec."]
        means = ([comp["baseline_44"]["mean"], comp["old_recipe_44"]["mean"]]
                 + [x["mean"] for x in read(FINAL / "receita_congelada.json")["confirmation"]])
        stds = ([comp["baseline_44"]["std"], comp["old_recipe_44"]["std"]]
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
    prep = read(FINAL / "dados/preprocessamento.json")
    runs = pd.read_csv(FINAL / "experimentos.csv")
    c = s["comparisons"]
    rec = s["recommended"]
    test = s["test_2026"]
    first_test = s["test_2023_2025"]
    pred = pd.read_csv(OUT / "predicoes_2026_retrospectivo.csv")
    first = pred.loc[pred.id.eq(pred.id.iloc[0])].iloc[0]
    selected_run = FINAL / "logs" / rec["run_ids"][0]
    fixed_lr = n(rec["lr"], 6)
    best = s["lowest_confirmation"]
    diff = np.array(rec["values"]) - np.array(best["values"])
    history = '../04_resultados/rodada_tratada/protocolo_final/'
    result_rows = [
        ("Primeiro MLP: Adam 0,001", "43", n(c["first_train_43"]["mean"]), fmt_pairs(c["first_train_43"]["values"])),
        ("AdamW constante sem duração", "43", n(c["old_recipe_43"]["mean"]), fmt_pairs(c["old_recipe_43"]["values"])),
        ("Adam inicial com duração", "44", n(c["baseline_44"]["mean"]), fmt_pairs(c["baseline_44"]["values"])),
        ("AdamW constante com duração — escolha", "44", n(rec["mean"]), fmt_pairs(rec["values"])),
        ("Muon + aquecimento + cosseno", "44", n(best["mean"]), fmt_pairs(best["values"])),
    ]
    result_table = table(["Treino", "Entradas", "MAE médio", "Sementes 17 / 29 / 43"], result_rows)
    confirm_rows = [(x["optimizer"].title() + " · " + x["schedule"], n(x["mean"]), n(x["std"]))
                    for x in read(FINAL / "receita_congelada.json")["confirmation"]]
    confirm_table = table(["Finalista", "MAE médio", "Desvio"], confirm_rows)
    test_scores = test["mae"]
    test_table = table(["Modelo no mesmo grupo de 385 filmes", "MAE"], [
        ("Receita atual, sem substituir duração", n(test_scores["absolute_error_new"])),
        ("Receita anterior, com substituição", n(test_scores["absolute_error_previous"])),
        ("Modelo antigo, sem duração como entrada", n(test_scores["absolute_error_old_43"])),
    ])
    run_count = sum(len(pd.read_csv(p)) for p in [OUT / "controle_43/experimentos.csv", FINAL / "experimentos.csv"])
    genre_count = len(prep["genres"]) + 2
    lang_count = len(prep["languages_min100_train"]) + 1
    assert genre_count + lang_count + 4 == 44
    guide = f'''<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Desafio 3 — guia atual</title><link rel="stylesheet" href="{CSS}"></head><body>
<header class="hero"><p class="eyebrow">GBC073 · Desafio 3 · Matheus e Vanessa</p><h1>Prever notas de filmes, <span class="accent">do começo</span></h1><p class="lead">Agora só usamos filmes que têm duração válida. Você conhece MLP; o resto está explicado na ordem em que acontece.</p><div class="links"><a class="button primary" href="#problema">Começar</a><a class="button" href="../02_apresentacao/apresentacao_desafio3.html">Ver apresentação</a><a class="button" href="../04_resultados/painel.pdf">Painel PDF</a></div></header>
<div class="study-layout"><nav class="toc"><strong>Nesta ordem</strong><a href="#problema">1. O problema</a><a href="#dados">2. Os filmes</a><a href="#entradas">3. Entradas da rede</a><a href="#treino">4. Treino e erro</a><a href="#experimentos">5. Comparações</a><a href="#teste">6. Resultado e limite</a><a href="#defesa">7. Para apresentar</a></nav><main class="study-content">
<section id="problema"><span class="section-number">1 / O PROBLEMA</span><h2>O que queremos prever?</h2><p>Queremos estimar a <b>nota média no TMDB</b> de um filme, um número de 0 a 10. A resposta conhecida no CSV chama-se <code>vote_average</code>. Uma previsão de 6,4 para um filme cuja nota observada é 7,0 erra 0,6 ponto.</p><div class="flow"><span>Data + gêneros + idioma + duração</span><i>→</i><span>MLP</span><i>→</i><span>Nota estimada</span></div><p>É um problema de <b>regressão</b>, porque a saída é um número. A base é do TMDB; <code>imdb_id</code> é só um identificador, não uma nota do IMDb.</p><p>Antes do D3, os desafios usavam dados do professor. O primeiro modelo de filmes surgiu aqui. Chamamos o primeiro treino do MLP de <b>baseline</b>: Adam com taxa 0,001 constante. Outra referência, sem rede, responde a mediana das notas do treino para todos os filmes.</p></section>
<section id="dados"><span class="section-number">2 / ESCOLHER FILMES</span><h2>O que fizemos com os CSVs?</h2><p>Os 107 CSVs originais continuam intactos. Juntamos as linhas, deixamos uma por <code>id</code> (a de mais votos), exigimos estreia no período, nota entre 0 e 10 e pelo menos <b>10 votos</b>. Depois excluímos os filmes cuja <code>runtime</code> está vazia, não é um número finito ou é menor ou igual a zero. Zero nesse campo não significa filme de zero minuto: representa duração não informada.</p><pre><code>runtime = pd.to_numeric(frame.runtime, errors="coerce").to_numpy(dtype=float)
validos = np.isfinite(runtime) &amp; (runtime &gt; 0)
frame = frame.loc[validos].copy()</code></pre><p>Essa regra retirou <b>57</b> filmes do treino e <b>2</b> da validação. Ficaram <b>35.470</b> filmes de treino, até 2020, e <b>1.272</b> de validação, de 2021–2022. Os filmes dos períodos de teste também só são avaliados quando têm duração válida: em 2026, 10 dos antigos 395 ficaram de fora, restando 385.</p><div class="callout"><b>Por que não apagar linhas sem orçamento ou estúdio?</b><p>Essas colunas <b>não entram</b> no modelo atual. Exigimos apenas valores necessários às entradas usadas. Excluir por uma coluna ignorada faria perder filmes sem ajudar a rede.</p></div><p>O <code>vote_count</code> só decide elegibilidade; não vira entrada. <code>vote_average</code> é a resposta que queremos prever. Bilheteria e popularidade atual também ficam fora porque podem mostrar acontecimentos após a estreia.</p><p>O treino ajusta os pesos; a validação compara opções. Os dois períodos de teste já foram vistos em campanhas anteriores. Por isso a avaliação atual neles é <b>retrospectiva</b>, não uma prova independente de melhora.</p></section>
<section id="entradas"><span class="section-number">3 / TRANSFORMAR CADA FILME</span><h2>De uma linha do CSV para 44 números</h2><p>O MLP recebe números. Da data guardamos três: ano ajustado à escala do treino e dois números para o mês. Para os gêneros, cada gênero conhecido ganha uma posição. Num exemplo com quatro posições na ordem <code>[12, 18, 27, 53]</code>, o filme com IDs <code>[27, 53]</code> vira <code>[0, 0, 1, 1]</code>. Cada 1 significa “tem esse gênero”; a lista de IDs <b>não vira um número único</b>. Há posições extras para gênero vazio ou desconhecido.</p><p>O idioma funciona de modo parecido, mas há apenas um idioma original por filme. Num exemplo pequeno com posições <code>[en, pt, outro]</code>, o idioma <code>en</code> vira <code>[1, 0, 0]</code>. Idiomas que aparecem em pelo menos 100 filmes de treino têm posição própria; os demais usam “outro”. O limite de 100 aqui conta <b>filmes por idioma</b>, não votos do filme.</p><p>A duração entra como <b>um número</b>. Aplicamos <code>log1p</code> para comprimir a escala e depois ajustamos usando média e desvio das durações transformadas do <b>treino</b>. Não há duração inventada nem coluna de ausência.</p><pre><code>minutos = frame.runtime.to_numpy(dtype=float)  # todos já positivos
duracao = (np.log1p(minutos) - media_treino) / desvio_treino
# Resultado: uma coluna numérica por filme.</code></pre><div class="flow"><span>3 data</span><i>+</i><span>{genre_count} gêneros</span><i>+</i><span>{lang_count} idiomas</span><i>+</i><span>1 duração</span><i>=</i><span>44 entradas</span></div><p>Aprender vocabulário e médias só no treino impede que a validação conte a resposta à preparação. A nota nunca entra nesses 44 números.</p></section>
<section id="treino"><span class="section-number">4 / O MLP</span><h2>Como medimos e corrigimos o erro?</h2><p>A rede tem três camadas internas de 32 neurônios, com ReLU, e uma saída. Para cada filme, produz uma estimativa. Durante o treino, calculamos o <b>MSE</b>: média dos erros ao quadrado. Ele dá peso maior aos erros grandes e orienta a atualização dos pesos.</p><pre><code>previsao = model(x_lote) + media_notas_treino
erro = ((previsao - notas_lote) ** 2).mean()
erro.backward()
optimizer.step()</code></pre><h3>MAE: a conta com três filmes</h3><p>Imagine três filmes separados para conferir uma rede já treinada. Os números abaixo são inventados só para mostrar a conta. Para cada um, comparamos a previsão com a nota conhecida. O <b>erro absoluto</b> é a distância entre as duas notas: ignoramos se a rede chutou para cima ou para baixo.</p>{table(['Filme', 'Nota real', 'Previsão', 'Distância entre elas'], [('A', '7,0', '6,0', '1,0'), ('B', '8,0', '7,5', '0,5'), ('C', '5,0', '6,0', '1,0')])}<div class="formula">Somamos as distâncias: 1,0 + 0,5 + 1,0 = 2,5<br>Dividimos pelos 3 filmes: MAE = 2,5 ÷ 3 ≈ 0,83 ponto</div><p>A sigla vem de <b>erro absoluto médio</b>. “Absoluto” significa usar a distância sempre positiva. Se somássemos erros com sinal, uma previsão alta poderia cancelar uma baixa e fingir que a rede acertou. A conta no código é:</p><pre><code>erros = (previsoes - notas_reais).abs()  # distância de cada filme
mae = erros.mean()                       # média das distâncias</code></pre><h3>Para que serve saber esse número?</h3><p>Ele resume <b>quanto as previsões ficaram longe das notas reais, em média</b>. Na validação deste trabalho, calculamos essa distância nos <b>1.272 filmes</b> e dividimos por 1.272. Assim podemos comparar duas receitas <b>nos mesmos filmes</b>: 0,5271 é melhor que 0,5563 porque a distância média ficou menor. A diferença é 0,0292 ponto por filme, em média; é uma melhora pequena, que não diz sozinha se haverá ganho em outros anos.</p><div class="callout"><b>Como ler o nosso 0,5271</b><p>O MAE é calculado uma vez para cada treino. Repetimos o treino com as sementes 17, 29 e 43: os MAEs foram <b>{fmt_pairs(rec['values'])}</b>. A média desses três resultados é <b>{n(rec['mean'])}</b>. Portanto é uma média de três <em>MAEs de validação</em>, e cada MAE já é uma média dos erros dos 1.272 filmes.</p></div><p>O MAE <b>não diz que todo filme errou 0,53</b>: alguns podem ser previstos quase exatamente e outros podem errar vários pontos. Ele também não diz se a rede costuma prever alto ou baixo, porque essas direções foram descartadas. Olhar filmes individuais e comparar o mesmo conjunto continuam necessários.</p><p>Durante o treino usamos MSE, que eleva os erros ao quadrado para orientar a correção dos pesos. Para <b>avaliar e comunicar</b> o resultado usamos MAE, mais fácil de ler como distância média em pontos da escala de 0 a 10. <a href="../03_codigo/treino.py">Veja o cálculo completo em <code>treino.py</code></a> e a regra de exclusão em <a href="../03_codigo/duracao_completa.py"><code>duracao_completa.py</code></a>.</p></section>
<section id="experimentos"><span class="section-number">5 / COMPARAR</span><h2>O que melhorou na validação?</h2><p>Os cinco treinos abaixo usam os <b>mesmos 1.272 filmes de validação</b>. Cada valor é a média de três sementes. A segunda e a quarta linhas usam a mesma receita; a diferença é acrescentar a duração como entrada.</p>{result_table}<p>Com duração válida, o AdamW constante passou de <b>{n(c['old_recipe_43']['mean'])}</b> para <b>{n(rec['mean'])}</b>. A redução média foi <b>{n(c['duration_gain_same_films']['mean'])}</b> ponto e ocorreu nas três sementes. Isso sustenta o uso da duração <b>nesta validação</b>; não prova que apagar faltantes, isoladamente, melhora o modelo. A mudança também elimina a explicação da substituição.</p><p>O PDF pede comparação de otimizadores e agendas. Testamos SGD com momento, Nesterov, Adam, AdamW e Muon; pelo menos cinco taxas por otimizador; quatro maneiras de variar a taxa; e repetimos três finalistas com três sementes. A busca curta teve 800 passos e a confirmação, 2.400. Todas as execuções estão nos logs; você não precisa decorar todas as taxas.</p>{confirm_table}<p>A menor média da confirmação foi Muon com aquecimento e cosseno, <b>{n(best['mean'])}</b>, mas a diferença para AdamW constante foi <b>{n(diff.mean())}</b> ponto, menor que o desvio das diferenças pareadas (<b>{n(diff.std(ddof=1))}</b>). AdamW constante é mais simples e teve média <b>{n(rec['mean'])}</b>, menor que a seleção automática AdamW com aquecimento ({n(s['protocol_auto_selected']['mean'])}). Por isso ele é a receita recomendada para explicar e reproduzir. Não há teste formal de significância.</p><details><summary>Consulta: taxas, agendas, gráficos e seleção automática</summary><p>Taxa é o tamanho relativo dos ajustes dos pesos. Constante mantém esse valor; cosseno o reduz suavemente; aquecimento sobe no início e depois reduz; degraus reduzem em pontos fixos. <a href="../04_resultados/painel.pdf">O painel</a> mostra perda, gradiente, tamanho dos pesos e taxa no mesmo eixo, além de medidas por camada. A <a href="../04_resultados/rodada_duracao_completa/protocolo_final/receita_congelada.json">seleção automática</a> ficou registrada, mesmo sendo superada pelo controle mais simples. <a href="../04_resultados/rodada_duracao_completa/receita_recomendada.json">Decisão final</a>.</p></details></section>
<section id="teste"><span class="section-number">6 / RESULTADO</span><h2>E nos filmes posteriores?</h2><p>Nos <b>385 filmes</b> de janeiro a junho de 2026 com duração válida, a receita atual teve MAE <b>{n(test_scores['absolute_error_new'])}</b>. Compare sempre no mesmo grupo de filmes:</p>{test_table}<p>No período de 2023–2025, restaram <b>{first_test['n']}</b> filmes com duração válida. Neles, o MAE do modelo atual foi <b>{n(first_test['mae_new'])}</b>, contra <b>{n(first_test['mae_previous'])}</b> do modelo antigo sem duração. <a href="../04_resultados/rodada_duracao_completa/predicoes_2023_2025_retrospectivo.csv">Previsões por filme</a>.</p><p>O modelo atual errou menos nos dois grupos. Porém, ambos os períodos já tinham sido examinados nas rodadas anteriores. Essas são <b>comparações retrospectivas</b>; não podemos vendê-las como testes independentes nem afirmar que haverá a mesma vantagem em lançamentos futuros.</p><p>Exemplo escolhido pelo início da data, sem olhar o erro: <b>{html.escape(str(first.title))}</b> teve nota observada {n(first.vote_average, 2)}; a rede previu {n(first.prediction_new, 2)}, erro de {n(first.absolute_error_new, 2)} ponto. <a href="../../tmdb/{html.escape(str(first.source))}">CSV original</a>, linha {int(first.source_row)+2} contando o cabeçalho. Um exemplo ajuda a visualizar a conta; não representa sozinho todos os filmes.</p><div class="callout warning"><b>Limite importante</b><p>Os CSVs foram coletados depois dos lançamentos e não guardam a data em que cada atributo ficou disponível. Nosso teste temporal simula o problema com dados históricos; não demonstra previsão real antes da estreia. A base também foi coletada por popularidade.</p></div></section>
<section id="defesa"><span class="section-number">7 / SUA FALA</span><h2>O que vale guardar para a apresentação?</h2><p>“Queremos prever a nota média dos filmes no TMDB. Mantivemos só filmes com duração informada e positiva, sem inventar minutos. Transformamos data, gêneros, idioma e duração em 44 números e treinamos um MLP. Na mesma validação, acrescentar duração reduziu o erro médio de {n(c['old_recipe_43']['mean'])} para {n(rec['mean'])}. Seguimos o protocolo de otimizadores; AdamW constante ficou perto do melhor resultado com uma explicação mais simples. Em 2026, o erro foi {n(test_scores['absolute_error_new'])}, mas esse período já tinha sido consultado, então a comparação é retrospectiva.”</p><details><summary>Se o professor perguntar</summary><p><b>Por que excluir duração ausente?</b> Porque eram poucos filmes e a duração é uma entrada usada. Preferimos explicar uma regra única: só duração real e positiva.</p><p><b>Por que 10 votos?</b> Para evitar notas apoiadas em pouquíssimas avaliações; votos não entram na rede.</p><p><b>0,527 é bom?</b> É cerca de meio ponto de erro médio na validação. Para julgar, compare receitas nos mesmos filmes e conte a variação entre sementes.</p><p><b>AdamW venceu Muon?</b> Não demonstramos. A diferença entre as médias foi pequena diante da variação. Mantivemos AdamW constante pela simplicidade.</p><p><b>Por que MSE no treino e MAE no relatório?</b> O MSE pesa erros grandes na atualização; o MAE comunica a distância média em pontos de nota.</p></details><p><a href="../04_resultados/rodada_duracao_completa/resumo.json">Resumo numérico</a> · <a href="../04_resultados/experimentos.csv">Índice de execuções</a> · <a href="../02_apresentacao/apresentacao_desafio3.html">Slide e roteiro</a> · <a href="../05_entrega/desafio3.zip">Pacote atual</a>.</p><div class="footer"><p>Fontes: <a href="enunciado.pdf">enunciado do D3, pp. 1–3</a>, CSVs locais do TMDB, código e logs vinculados. As rodadas anteriores com substituição da duração continuam em <a href="../04_resultados/rodada_tratada/">histórico</a>. Prazo do enunciado: 14/10/2026 às 12h; arquivos locais não comprovam envio ao grupo.</p></div></section></main></div></body></html>'''
    (D3 / "01_estudo/guia_desafio3.html").write_text(guide, encoding="utf-8")
    slide = f'''<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>D3 — apresentação atual</title><link rel="stylesheet" href="{CSS}"></head><body class="presentation"><nav class="toolbar"><div class="links"><a href="../01_estudo/guia_desafio3.html">Guia</a><a href="slide.pdf">Slide PDF</a><a href="../04_resultados/painel.pdf">Painel</a><a href="#roteiro">Roteiro</a></div></nav><main class="sheet"><header class="sheet-header"><div><p class="eyebrow">Desafio 3 · GBC073</p><h1>Prever notas de filmes <span class="accent">sem inventar duração</span></h1></div><div class="authors">Matheus Dantas &amp; Vanessa Dias<br><small>TMDB · MLP · PyTorch</small></div></header><div class="cards"><div class="card"><h3>Filmes sem duração excluídos</h3><span class="metric">57 + 2</span><small>Treino + validação · duração precisa ser positiva</small></div><div class="card"><h3>MAE na validação</h3><span class="metric">{n(rec['mean'])}</span><small>AdamW constante · 44 entradas · 3 sementes</small></div><div class="card"><h3>2026, retrospectivo</h3><span class="metric">{n(test_scores['absolute_error_new'])}</span><small>385 filmes com duração válida · período já consultado</small></div></div><div class="slide-columns"><div class="slide-stack"><section class="card"><h3>1 / Dados e rede</h3><p>Data, gêneros, idioma e duração → <b>44 números</b> → MLP 32–32–32 → nota de 0 a 10.</p><p><b>Sem média/mediana de duração:</b> se faltar ou for ≤0, o filme sai. 35.470 treino; 1.272 validação.</p></section><section class="card"><h3>2 / Comparação obrigatória</h3><p>SGD com momento, Nesterov, Adam, AdamW e Muon. ≥5 taxas, 4 agendas, 3 finalistas × 3 sementes. Busca: 800 passos; confirmação: 2.400.</p><pre><code>erro = ((previsao - nota) ** 2).mean()
erro.backward()
optimizer.step()</code></pre></section></div><div class="slide-stack"><section class="card"><h3>3 / O efeito da duração, nos mesmos filmes</h3><p>AdamW constante, sem duração: <b>{n(c['old_recipe_43']['mean'])}</b>.<br>Com duração válida: <b>{n(rec['mean'])}</b>.<br>Redução média: <b>{n(c['duration_gain_same_films']['mean'])}</b> ponto, nas três sementes.</p><p>MAE = soma das distâncias entre previsão e nota ÷ número de filmes. Menor é melhor.</p></section><section class="card recipe"><h3>4 / Escolha simples e defensável</h3><p>Muon teve menor média: <b>{n(best['mean'])}</b>. A diferença para AdamW constante foi pequena diante da variação pareada. Escolhemos <b>AdamW constante</b>, taxa {fixed_lr}, sem alegar vitória estatística.</p><p>2026: {n(test_scores['absolute_error_previous'])} anterior → {n(test_scores['absolute_error_new'])} atual, nos mesmos 385 filmes. <b>É retrospectivo.</b></p></section></div></div><div class="diagnosis"><strong>SINAIS REGISTRADOS</strong> · Perda, gradiente, tamanho dos pesos, taxa e medidas por camada no <a href="../04_resultados/painel.pdf">painel PDF</a>. O controle com taxa 1 gerou salto no erro.</div><div class="test-banner"><div><strong>CONCLUSÃO</strong><br>A duração ajudou na validação; excluir faltantes simplificou a preparação. O desempenho futuro segue sem teste novo independente.</div><div class="test-numbers">{n(rec['mean'])}<small>MAE · validação</small></div></div><div class="slide-bottom"><span>Testes antigos preservados; comparação de 2026 rotulada retrospectiva.</span><span>{run_count} registros nesta rodada · logs reproduzíveis</span></div></main><section class="speaker-notes" id="roteiro"><h2>Roteiro de cerca de três minutos</h2><ol><li><b>Problema:</b> prever a nota média TMDB, de 0 a 10, a partir de quatro grupos de características. MAE soma as distâncias entre previsão e nota real e divide pelo número de filmes; por isso é um erro médio em pontos.</li><li><b>Dados:</b> mantivemos apenas filmes com duração positiva. Saíram 57 do treino e 2 da validação. Não usamos uma duração inventada.</li><li><b>Rede:</b> transformamos cada filme em 44 números e passamos pelo MLP de três camadas de 32 neurônios.</li><li><b>Protocolo:</b> comparamos os cinco otimizadores, taxas, quatro agendas e três sementes. O primeiro treino é Adam 0,001; não existia modelo de filmes no D1 ou D2.</li><li><b>Resultado:</b> com os mesmos filmes, acrescentar duração reduziu o MAE de {n(c['old_recipe_43']['mean'])} para {n(rec['mean'])}. O Muon chegou a {n(best['mean'])}; a diferença foi pequena diante da variação, então mantivemos AdamW constante.</li><li><b>Limite:</b> no grupo de 385 filmes de 2026, o MAE atual foi {n(test_scores['absolute_error_new'])}. Esse teste já era conhecido; não serve como confirmação independente.</li></ol><p><a href="../01_estudo/guia_desafio3.html">O guia explica cada passo</a>. Evidência: <a href="../04_resultados/rodada_duracao_completa/resumo.json">resumo</a>, <a href="../04_resultados/rodada_duracao_completa/protocolo_final/experimentos.csv">execuções</a> e <a href="../04_resultados/painel.pdf">gráficos</a>. Formato do slide: enunciado, p. 3.</p></section></body></html>'''
    (D3 / "02_apresentacao/apresentacao_desafio3.html").write_text(slide, encoding="utf-8")
    plot()
    import sys
    sys.path.insert(0, str(D3 / "_apoio"))
    from gerar_materiais import export_pdf
    export_pdf()
    print("Guia, apresentação, painel e slide atualizados a partir da nova rodada.")


if __name__ == "__main__":
    generate()
