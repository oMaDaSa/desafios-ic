"""Incorpora ao HTML gráficos e medidas das execuções arquivadas do D4."""
from base64 import b64encode
from html import escape
from io import BytesIO
import math
import json
import re

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

from exportar_construtor import SLIDE
from gerar_painel import FINAL, RESULTS, SEEDS, learning_schedule, number, read

REFINEMENT = RESULTS / "refino_mlp"
RUNS = FINAL / "logs" / "aleatorio" / "muon_sem_pessoas"
D3 = RESULTS.parent.parent / "desafio_3" / "04_resultados"
CHART_BG = "#101c30"
CHART_TEXT = "#d5e3f3"
CHART_COLORS = ("#78d5ff", "#d8adef", "#80e5bb", "#ffd492")
CHART_SIZE = (7.6, 2.45)
CHART_DPI = 180
CHART_BOX = (0.10, 0.17, 0.86, 0.77)


def plot(rows, axis, caption, *, bars=False):
    left, right = axis[0], axis[-1]
    position = lambda value: 100 * (value - left) / (right - left)
    ticks = "".join(
        f'<span style="--pos:{position(tick):g}%">{number(tick, 2)}</span>' for tick in axis
    )
    lines = []
    for label, note, value, selected in rows:
        if not left <= value <= right:
            raise ValueError(f"Valor fora do eixo de MAE para {label}")
        detail = f"<small>{escape(note)}</small>" if note else ""
        lines.append(
            f'<li class="plot-row{" chosen-row" if selected else ""}">'
            f'<span class="plot-label">{escape(label)}{detail}</span>'
            f'<span class="plot-track" aria-hidden="true"><i style="--pos:{position(value):.4f}%"></i></span>'
            f'<strong class="plot-value">{number(value)}</strong></li>'
        )
    return (
        f'<figure class="mae-plot{" with-bars" if bars else ""}" style="--grid-step:{100 / (len(axis) - 1):g}%" '
        f'aria-label="Comparação de MAE em pontos">'
        f'<div class="plot-axis" aria-hidden="true"><span class="axis-ticks">{ticks}</span></div>'
        f'<ul>{"".join(lines)}</ul><figcaption>{escape(caption)}</figcaption></figure>'
    )


def metrics(rows):
    lines = []
    for label, value, selected in rows:
        modifier = ' class="selected"' if selected else ""
        lines.append(f'<div{modifier}><dt>{escape(label)}</dt><dd>{number(value)}</dd></div>')
    return f'<dl class="compact-metrics">{"".join(lines)}</dl>'


def count(value):
    return f"{value:,}".replace(",", ".")


def experiment_table(headings, rows):
    head = "".join(f'<th scope="col">{escape(label)}</th>' for label in headings)
    items = []
    for name, values, selected in rows:
        modifier = ' class="selected"' if selected else ""
        cells = "".join(f"<td>{escape(value)}</td>" for value in values)
        items.append(f'<tr{modifier}><th scope="row">{escape(name)}</th>{cells}</tr>')
    return f'<table class="experiment-table"><thead><tr>{head}</tr></thead><tbody>{"".join(items)}</tbody></table>'


def vote_and_credit_evidence(confirmation):
    results = read(RESULTS / "votos_e_creditos" / "validacao.json")
    cuts = {int(key): results[key] for key in ("10", "20", "50", "100")}
    baseline = cuts[10]
    assert math.isclose(baseline["validacao"]["10"]["mae"], confirmation["referencia"]["media"], abs_tol=1e-7)
    rows = [(label, f'{count(row["filmes_treino"])} filmes', row["media"], False)
            for key, label in (("min4", "4+ votos"), ("min6", "6+ votos")) for row in (confirmation[key],)]
    def elapsed(row):
        return f'{number(row["tempo_mediano_s"], 1)} s'

    rows.extend((f"{cutoff}+ votos", f'{count(row["filmes_treino"])} filmes · {elapsed(row)}',
                 row["validacao"]["10"]["mae"], cutoff == 10) for cutoff, row in cuts.items())
    left = min(.55, math.floor(min(value for _, _, value, _ in rows) * 20) / 20)
    right = max(.60, math.ceil(max(value for _, _, value, _ in rows) * 20) / 20)
    high = {cutoff: row["validacao"]["100"]["mae"] for cutoff, row in cuts.items()}
    best_high = min(high, key=high.get)
    people = {"10": "Só metadados", "direcao": "+ Direção", "elenco": "+ Elenco",
              "direcao_e_elenco": "+ Direção e elenco"}
    best_people = min((key for key in people if key != "10"), key=lambda key: results[key]["validacao"]["10"]["mae"])
    best = results[best_people]
    gain = baseline["validacao"]["10"]["mae"] - best["validacao"]["10"]["mae"]
    extra = best["parametros"] - baseline["parametros"]
    credit_note = (
        f'Melhor ganho com nomes: <strong>{number(gain)} ponto</strong> por {count(extra)} parâmetros a mais.'
        if gain > 0 else 'O menor MAE foi o da rede só com metadados.'
    )
    return {
        "votos": plot(rows, np.linspace(left, right, 5),
                      "Mesmos 5.844 filmes de 10+ votos. MAE médio em três sementes."),
        "votos-altos": metrics([(f'Treino com {cutoff}+ votos', value, cutoff == best_high)
                                for cutoff, value in high.items()]) +
            f'<p class="chart-foot">MAE nos mesmos {count(baseline["validacao"]["100"]["filmes"])} filmes de 100+ votos. '
            f'Os tempos são medianas de três treinos de 2.400 passos na CPU.</p>',
        "creditos": experiment_table(("Modelo", "Entradas", "Parâmetros", "MAE", "Treino"), [
            (label, (str(row["entradas"]), count(row["parametros"]), number(row["validacao"]["10"]["mae"]),
                     elapsed(row)), key == "10") for key, label in people.items() for row in (results[key],)
        ]),
        "resumo-creditos": f'<p class="summary-band">{credit_note} MAE médio e tempo mediano em três sementes na mesma validação de 10+ votos.</p>',
    }


def comparison_plots():
    confirmation = read(REFINEMENT / "selecao.json")["aleatorio"]
    screening = read(REFINEMENT / "triagem.json")["variantes"]
    test_refined = read(REFINEMENT / "teste_retrospectivo.json")["aleatorio"]
    test = read(FINAL / "teste.json")["aleatorio"]
    broad = read(RESULTS / "rodada_mae" / "teste_retrospectivo.json")["aleatorio"]["comparacao"]["base"]
    films = pd.read_csv(REFINEMENT / "predicoes_aleatorio.csv").query("vote_count >= 10")
    if films.id.nunique() != len(films) or len(films) != test["filmes"]:
        raise ValueError("Diagnóstico por nota real precisa conter os mesmos filmes do teste de 10+")
    ratings = films.vote_average
    dot_axis = (0.55, 0.56, 0.57, 0.58, 0.59, 0.60)
    return {
        **vote_and_credit_evidence(confirmation),
        "arquiteturas": plot([
            (label, "", screening[key]["media"], key == "referencia")
            for key, label in (("rasa32", "1 × 32"), ("rasa128", "1 × 128"), ("referencia", "3 × 32"),
                               ("larga64", "3 × 64"), ("profunda32", "6 × 32"))
        ], dot_axis, "1.200 passos · média de duas sementes."),
        "treino-completo": metrics([
            ("3 × 64 · 14.721 parâmetros", confirmation["larga64"]["media"], False),
            ("3 × 32 · 5.313 parâmetros", confirmation["referencia"]["media"], True),
        ]),
        "geral": plot([
            ("Palpite pela mediana", "", test["mae_mediana"], False),
            ("MLP treinada com 1+ voto", "", broad["10_mais"]["mae"], False),
            ("MLP treinada com 10+ votos", "", test["mae"], True),
        ], (0, 0.2, 0.4, 0.6, 0.8), "Teste aleatório retrospectivo nos mesmos 5.838 filmes de 10+ votos.", bars=True),
        "faixas": plot([
            (name, f"{int(mask.sum()):,}".replace(",", ".") + " filmes",
             (films.loc[mask, "referencia"] - ratings[mask]).abs().mean(), name == "De 6 a 8")
            for name, mask in (("Abaixo de 6", ratings.lt(6)), ("De 6 a 8", ratings.between(6, 8)), ("Acima de 8", ratings.gt(8)))
        ], (0, 0.4, 0.8, 1.2, 1.6), "A mesma MLP erra mais nos extremos. 63% das notas reais estão entre 6 e 8.", bars=True),
    }


def optimization_evidence():
    d3 = read(D3 / "rodada_duracao_completa" / "resumo_apresentacao.json")
    runs = pd.read_csv(D3 / "experimentos.csv")
    cosine = runs.query("phase == 'confirm' and optimizer == 'muon' and schedule == 'cosine'")
    assert set(cosine.seed) == {17, 29, 43} and len(cosine) == 3
    initial = read(RESULTS / "selecao_validacao.json")["aleatorio"]["comparacao"]
    adam, muon = (initial[key]["mae_medio"] for key in ("adam_sem_pessoas", "muon_sem_pessoas"))
    return {
        "confirmacao-otimizador": metrics([
            (f'Adam · taxa constante de {number(d3["baseline"]["lr"], 3)}', d3["baseline"]["mean"], False),
            ("AdamW · aquecimento + cosseno", d3["original_frozen_choice"]["mean"], False),
            ("Muon · cosseno", cosine.val_mae.mean(), False),
            ("Muon · aquecimento + cosseno", d3["chosen_finalist"]["mean"], True),
        ]),
        "checagem-otimizador": f'MAE médio de <strong>{number(adam)} → {number(muon)}</strong> com Muon + AdamW.',
    }


def compact_chart(*, steps=None, decimals=2, box=CHART_BOX):
    fig = Figure(figsize=CHART_SIZE, dpi=CHART_DPI, facecolor=CHART_BG)
    ax = fig.add_axes(box, facecolor=CHART_BG)
    if steps is not None:
        ax.set(xlim=(0, steps), xticks=np.linspace(0, steps, 5, dtype=int))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value):,}".replace(",", ".")))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: number(value, decimals)))
    ax.tick_params(colors=CHART_TEXT, labelsize=13, length=0, pad=5)
    ax.grid(axis="y", color="#2d425b", lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#496681")
    return fig, ax


def chart_image(fig, alt):
    stream = BytesIO()
    fig.savefig(stream, format="png")
    encoded = b64encode(stream.getvalue()).decode("ascii")
    width, height = (int(value * CHART_DPI) for value in fig.get_size_inches())
    return f'<img src="data:image/png;base64,{encoded}" width="{width}" height="{height}" alt="{escape(alt, quote=True)}">'


def chart_legend(ax, columns, location="upper right"):
    ax.legend(loc=location, ncols=columns, frameon=False, fontsize=11, labelcolor=CHART_TEXT,
              handlelength=1.4, columnspacing=1.0, borderaxespad=.35)


def training_plots():
    curve = pd.read_csv(RUNS / "s17" / "curvas.csv")
    config = read(RUNS / "s17" / "resultado.json")
    steps, warmup, rate = learning_schedule(config)
    last = int(steps[-1])
    low, high = 0.54, 0.75
    fig, ax = compact_chart(steps=last)
    ax.axvspan(0, warmup, color="#a881d8", alpha=0.14)
    frames = {seed: pd.read_csv(RUNS / f"s{seed}" / "curvas.csv") for seed in SEEDS[1:]}
    frames[SEEDS[0]] = curve
    for seed, color in zip(SEEDS, CHART_COLORS):
        series = frames[seed]
        ax.plot(series.step, series.val_mae, color=color, marker="o", markersize=2.7,
                lw=2.4 if seed == "17" else 1.7, label=seed, zorder=4 if seed == "17" else 3)
    ax.set(ylim=(low, high), yticks=(0.55, 0.65, 0.75))
    chart_legend(ax, 3)
    x, y, w, h = CHART_BOX
    frame = [
        {
            "step": int(row.step), "mae": float(row.val_mae),
            "left": 100 * (x + w * row.step / last),
            "top": 100 * (1 - y - h * (row.val_mae - low) / (high - low)),
        }
        for row in curve.itertuples(index=False)
    ]
    start, end = frame[0], frame[-1]
    interactive = (
        chart_image(fig, f'Curvas de MAE de validação em três sementes. Na semente 17, o erro cai de '
                    f'{number(start["mae"])} para {number(end["mae"])} após 2.400 passos.')
        +
        f'<span id="curve-marker" aria-hidden="true" style="left:{end["left"]:.5f}%;top:{end["top"]:.5f}%"></span>'
    )
    data = json.dumps(frame, separators=(",", ":"))
    images = {
        "curve": interactive,
        "curve-data": f'<script id="learn-points" type="application/json">{data}</script>',
        "curve-final": f'Passo 2.400 · MAE {number(end["mae"])}',
        "taxa-muon": f'{number(config["lr"], 5)} → {number(curve.iloc[-1]["lr"], 6)}',
        "taxa-adamw": f'{number(config["aux_lr"], 1)} → {number(curve.iloc[-1]["lr_aux"], 3)}',
    }
    fig, ax = compact_chart(steps=last)
    ax.axvspan(0, warmup, color="#a881d8", alpha=.14)
    ax.plot(steps, rate * config["lr"], color=CHART_COLORS[0], lw=2.4, label="Muon")
    ax.plot(steps, rate * config["aux_lr"], color=CHART_COLORS[2], lw=2.4, label="AdamW")
    ax.set(ylim=(0, .104), yticks=(0, .05, .10))
    chart_legend(ax, 2)
    images["rates"] = chart_image(fig, "Taxas de aprendizado de Muon e AdamW. Sobem por 240 passos e decaem em cosseno.")

    fig, ax = compact_chart(steps=last, decimals=1)
    ax.plot(curve.step, curve.grad_global, color=CHART_COLORS[0], lw=2.2, marker="o", markersize=2.7)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    images["gradient"] = chart_image(fig, "Norma global L2 do gradiente nos passos registrados da semente 17.")

    fig, ax = compact_chart(steps=last)
    for field, label, color in zip(
        ("rho_hidden1", "rho_hidden2", "rho_hidden3", "rho_head"),
        ("Oculta 1", "Oculta 2", "Oculta 3", "Saída"), CHART_COLORS,
    ):
        ax.plot(curve.step, 100 * curve[field], color=color, lw=1.7, marker="o", markersize=2.3, label=label)
    ax.set_yscale("log")
    ax.set_yticks([.01, .1, 1, 10], labels=["0,01", "0,1", "1", "10"])
    chart_legend(ax, 2)
    images["layer-updates"] = chart_image(fig, "Atualização relativa em porcentagem por camada, em escala logarítmica. Cai no fim do treino.")
    return images


def paired_chart(labels, items, alt):
    fig, ax = compact_chart(decimals=3, box=(.105, .28, .855, .65))
    positions = list(range(len(labels)))
    for seed, color in zip(SEEDS, CHART_COLORS):
        ax.plot(positions, [item["por_semente"][seed] for item in items], color=color,
                marker="o", ms=4, lw=1.8, label=seed)
    means = [np.mean(list(item["por_semente"].values())) for item in items]
    ax.scatter(positions, means, marker="D", s=25, color=CHART_TEXT, zorder=6, label="Média")
    ax.set(ylim=(.561, .579), xlim=(-.25, len(labels) - .75), yticks=(.562, .568, .574))
    ax.set_xticks(positions, [f"{label}\n{number(mean)}" for label, mean in zip(labels, means)])
    chart_legend(ax, 4, "upper center")
    return chart_image(fig, alt)


def export():
    source = SLIDE.read_text(encoding="utf-8")
    activations = read(RESULTS / "ativacoes" / "validacao.json")
    images = {
        "activations": paired_chart(("ReLU", "Leaky ReLU", "tanh"),
                                    [activations[key] for key in ("relu", "leaky_relu", "tanh")],
                                    "MAE por semente e média. ReLU 0,5684, Leaky ReLU 0,5703, tanh 0,5695."),
    }
    for key, value in {**comparison_plots(), **optimization_evidence(), **training_plots(), **images}.items():
        source, count = re.subn(
            rf"(<!-- {key} -->).*?(<!-- /{key} -->)",
            lambda match: match[1] + value + match[2], source, flags=re.DOTALL,
        )
        if count != 1:
            raise ValueError(f"Marcador ausente ou duplicado no HTML: {key}")
    SLIDE.write_text(source, encoding="utf-8")


if __name__ == "__main__":
    export()
