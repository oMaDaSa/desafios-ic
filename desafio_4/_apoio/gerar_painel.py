"""Pranchas técnicas do protocolo aleatório de 10+ votos, a partir dos logs."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "04_resultados"
FINAL = RESULTS / "final_10_votos"
INK = "#163049"
MUTED = "#4a6179"
BLUE = "#17629b"
GREEN = "#008772"
PURPLE = "#8757a8"
COLORS = (BLUE, GREEN, PURPLE)
SEEDS = ("17", "29", "43")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def number(value, digits=4):
    return f"{value:.{digits}f}".replace(".", ",")


def page(title, subtitle, footer, n):
    fig = plt.figure(figsize=(13.33, 7.5), facecolor="white")
    fig.text(.065, .93, title, fontsize=23, weight="bold", color=INK)
    fig.text(.065, .885, subtitle, fontsize=12, color=MUTED)
    fig.text(.065, .055, footer, fontsize=10, color=MUTED, linespacing=1.5)
    fig.text(.93, .055, f"{n} / 4", ha="right", fontsize=10, color=MUTED)
    return fig


def axis(fig, bbox, title, ylabel=None):
    ax = fig.add_axes(bbox)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#a2b2c4")
    ax.set_title(title, loc="left", fontsize=14, weight="bold", color=INK, pad=13)
    ax.tick_params(labelsize=11, colors=INK)
    ax.grid(axis="y", color="#e5ebf1", linewidth=.8)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK, fontsize=11)
    return ax


def draw_outcome(pdf, test):
    mae = test["mae"]
    median = test["mae_mediana"]
    gain = (median - mae) / median * 100
    fig = page(
        "Quanto a MLP errou no teste?",
        "Teste aleatório retrospectivo · mesmos 5.838 filmes com 10+ votos · checkpoint da semente 17",
        "O MAE mede distância média em pontos de nota. A mediana do treino foi 6,3.\n"
        "Fonte: resultados/teste.json", 1,
    )
    ax = axis(fig, [.19, .23, .45, .51], "Erro absoluto médio")
    labels = ["Sempre prever 6,3", "MLP de 98 entradas"]
    bars = ax.barh(labels, [median, mae], color=["#8eaccc", BLUE], height=.46)
    ax.invert_yaxis()
    ax.set_xlim(0, .87)
    ax.set_xlabel("MAE (pontos) · menor é melhor")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: number(x, 1)))
    ax.tick_params(axis="y", left=False, pad=9)
    ax.bar_label(bars, labels=[number(median), number(mae)], padding=8, fontsize=13, color=INK, weight="bold")
    ax.grid(visible=False, axis="y")
    ax.grid(axis="x", color="#e5ebf1")
    fig.text(.71, .65, f"{number(gain, 1)}%", fontsize=40, color=GREEN, weight="bold")
    fig.text(.71, .59, "de redução de MAE\nfrente ao palpite constante", fontsize=15, color=INK, va="top")
    fig.text(.71, .43, "39.230 filmes elegíveis", fontsize=15, weight="bold", color=INK)
    fig.text(.71, .385, "27.548 treino · 5.844 validação\n5.838 teste", fontsize=13, color=MUTED, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def draw_validation(pdf, selection, activations):
    fig = page(
        "Quais mudanças valeram a pena?",
        "MAE no último passo · mesmas partições · cada linha liga a mesma semente",
        "Créditos: redução média de 0,0014, abaixo do limiar de 0,005. A inicialização Kaiming foi fixa no teste de ativações.\n"
        "Fontes: resultados/selecao.json e resultados/ativacoes.json", 2,
    )
    comparison = selection["comparacao"]
    for box, title, labels, items in (
        ([.10, .22, .36, .50], "Direção e elenco", ["Sem nomes", "Com nomes"],
         [comparison[name] for name in ("muon_sem_pessoas", "muon_com_pessoas")]),
        ([.57, .22, .36, .50], "Ativação nas ocultas", ["ReLU", "Leaky ReLU", "tanh"],
         [activations[name] for name in ("relu", "leaky_relu", "tanh")]),
    ):
        ax = axis(fig, box, title, "MAE de validação")
        xs = range(len(labels))
        for seed, color in zip(SEEDS, COLORS):
            ax.plot(xs, [item["por_semente"][seed] for item in items],
                    color=color, marker="o", lw=1.7, ms=5, label=f"Semente {seed}")
        means = [np.mean(list(item["por_semente"].values())) for item in items]
        ax.scatter(xs, means, marker="D", s=56, c=INK, edgecolors="white", linewidths=.8, zorder=5,
                   label="Média")
        ax.set_xticks(list(xs), [f"{label}\n{number(mean)}" for label, mean in zip(labels, means)])
        ax.set_xlim(-.23, len(labels) - .77)
        ax.set_ylim(.561, .575)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: number(x, 3)))
        if len(labels) == 3:
            handles, texts = ax.get_legend_handles_labels()
            fig.legend(handles, texts, loc="upper center", bbox_to_anchor=(.5, .83), ncol=4,
                       frameon=False, fontsize=10)
    pdf.savefig(fig)
    plt.close(fig)


def draw_training(pdf, curves, config):
    warm = int(config["passos_previstos"] * .1)
    steps = np.arange(1, config["passos_previstos"] + 1)
    phase = np.maximum(steps - warm, 0) / (steps[-1] - warm)
    lr = np.where(steps <= warm, steps / warm, .01 + .99 * (.5 * (1 + np.cos(np.pi * phase))))
    for frame in curves:
        sampled = lr[frame.step.to_numpy() - 1]
        np.testing.assert_allclose(frame.lr, sampled * config["lr"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(frame.lr_aux, sampled * config["aux_lr"], atol=1e-10, rtol=0)
    fig = page(
        "Como o erro e as taxas mudaram?",
        "MLP sem direção e elenco · MSE no treino · MAE na validação · 2.400 passos, lote 128",
        "A taxa nominal sobe por 240 passos e cai até 1% do máximo. O último checkpoint foi usado na avaliação.\n"
        "Fonte: resultados/curvas/", 3,
    )
    val = axis(fig, [.09, .23, .38, .52], "MAE de validação", "MAE (pontos)")
    agenda = axis(fig, [.58, .23, .35, .52], "Taxas nominais", "Taxa de aprendizado")
    for seed, frame, color in zip(SEEDS, curves, COLORS):
        val.plot(frame.step, frame.val_mae, color=color, marker="o", ms=3, lw=1.5, label=f"Semente {seed}")
    agenda.plot(steps, lr * config["lr"], label="Muon · matrizes ocultas", color=BLUE, lw=2)
    agenda.plot(steps, lr * config["aux_lr"], label="AdamW · saída e vieses", color=GREEN, lw=2)
    agenda.axvline(warm, color="#6d8098", linestyle=":", lw=1)
    val.set_yticks([.58, .62, .66, .70, .74])
    for ax in (val, agenda):
        ax.legend(frameon=False, fontsize=10)
        ax.set_xlabel("Passo")
        ax.set_xlim(0, steps[-1])
        ax.set_xticks([0, 600, 1200, 1800, 2400])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: number(x, 2)))
    pdf.savefig(fig)
    plt.close(fig)


def draw_signals(pdf, curve):
    observed = len(curve)
    clipped = int(curve["grad_global"].gt(5).sum())
    last_grad = curve["grad_global"].iloc[-1]
    fig = page(
        "Quanto a rede atualizou seus parâmetros?",
        "Sinais observados na semente 17 · passo 1 e a cada 100 passos",
        f"O gradiente global ficou em {number(last_grad, 3)} no último passo e a atualização relativa caiu no fim do cosseno.\n"
        f"Limiar de clipping ultrapassado em {clipped} de {observed} registros. Fonte: resultados/curvas/s17.csv.", 4,
    )
    grad = axis(fig, [.09, .24, .38, .51], "Gradiente antes do clipping", "Norma global L2")
    shift = axis(fig, [.58, .24, .35, .51], "Atualização por camada", "Percentual da norma dos parâmetros")
    grad.plot(curve.step, curve.grad_global, color=BLUE, marker="o", ms=4, label="Norma observada")
    grad.axhline(5, ls="--", lw=1.4, color="#aa6040", label="Limiar 5")
    grad.set_ylim(0, 5.6)
    for field, label, color in zip(
        ("rho_hidden1", "rho_hidden2", "rho_hidden3", "rho_head"),
        ("Oculta 1", "Oculta 2", "Oculta 3", "Saída"),
        (*COLORS, "#aa6040"),
    ):
        shift.plot(curve.step, 100 * curve[field], lw=1.5, marker="o", ms=3, color=color, label=label)
    shift.set_yscale("log")
    for ax in (grad, shift):
        ax.set_xlabel("Passo")
        ax.set_xlim(0, 2400)
        ax.set_xticks([0, 600, 1200, 1800, 2400])
        ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=9)
    pdf.savefig(fig)
    plt.close(fig)


def generate():
    matplotlib.rcParams["pdf.fonttype"] = 42
    final_test = read(FINAL / "teste.json")["aleatorio"]
    assert final_test["execucao"] == "aleatorio/muon_sem_pessoas/s17"
    folder = FINAL / "logs" / "aleatorio" / "muon_sem_pessoas"
    curves = [pd.read_csv(folder / f"s{seed}" / "curvas.csv") for seed in SEEDS]
    config = read(folder / "s17" / "resultado.json")
    with PdfPages(RESULTS / "painel.pdf", metadata={"Title": "Painel técnico · Previsão de notas no TMDB"}) as pdf:
        draw_outcome(pdf, final_test)
        draw_validation(pdf, read(FINAL / "selecao.json"), read(RESULTS / "ativacoes" / "validacao.json"))
        draw_training(pdf, curves, config)
        draw_signals(pdf, curves[0])


if __name__ == "__main__":
    generate()
