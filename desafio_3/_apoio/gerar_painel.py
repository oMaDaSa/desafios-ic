"""Painel e roteiro do D3 a partir dos CSVs existentes; não executa treinos."""
from __future__ import annotations

import html
import json
import sys
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd

D3 = Path(__file__).resolve().parent.parent
ROUND = D3 / "04_resultados/rodada_duracao_completa"
FINAL = ROUND / "protocolo_final"
sys.path.insert(0, str(D3 / "03_codigo"))
from resumo_resultados import salvar_resumo
ASSETS = D3 / "_apoio/recursos/painel"
UNSTABLE = "lr_adamw_0p31622777"
COLORS = {"sgd": "#956127", "nesterov": "#8b5db5",
          "adam": "#5267b0", "adamw": "#007caa", "muon": "#188568"}
NAMES = {"sgd": "SGD com momento", "nesterov": "SGD com Nesterov",
         "adam": "Adam", "adamw": "AdamW", "muon": "Muon + AdamW auxiliar"}
SCHEDULES = {"constant": "Constante", "cosine": "Cosseno",
             "warmup_cosine": "Aquecimento + cosseno", "step": "Degraus"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def number(value, digits=4):
    return f"{value:.{digits}f}".replace(".", ",")


def rate(value):
    return f"{value:.6g}".replace(".", ",")


def curve(run_id):
    data = pd.read_csv(FINAL / "logs" / run_id / "curvas.csv")
    assert data.step.is_unique and data.step.is_monotonic_increasing
    return data


def figure(title, subtitle, shape, *, size=(14, 9), **kwargs):
    fig, axes = plt.subplots(*shape, figsize=size, **kwargs)
    fig.text(.065, .962, title, fontsize=21, weight="bold", color="#17324a")
    fig.text(.065, .924, subtitle, fontsize=11, color="#46566a")
    return fig, axes


def footer(fig, text, page):
    fig.text(.065, .12, text, fontsize=10, color="#33465c", va="top", linespacing=1.55)
    fig.text(.065, .018, "D3 · TMDB · duração válida · fontes: protocolo_final/experimentos.csv e logs/<execução>/curvas.csv",
             fontsize=8, color="#627182")
    fig.text(.95, .018, f"{page} / 6", fontsize=10, ha="right", color="#17324a")


def polish(axes):
    for ax in np.asarray(axes).flat:
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        if ax.get_yscale() != "log" and not isinstance(ax.yaxis.get_major_locator(), FixedLocator):
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}".replace(".", ",")))
        ax.tick_params(labelsize=10)


def save(pdf, fig, filename):
    pdf.savefig(fig, facecolor="white")
    fig.savefig(ASSETS / f"{filename}.svg", metadata={"Date": None}, facecolor="white")
    plt.close(fig)


def plot_schedules(pdf, runs):
    fig, ax = figure("02 / Qual agenda deu o menor erro?",
        "800 passos · lote 128 · semente 17 · taxa ajustada por otimizador · menor MAE é melhor", (1, 1))
    for opt, offset, marker in [("muon", -.12, "o"), ("adamw", .12, "s")]:
        part = runs.loc[runs.phase.eq("schedule") & runs.optimizer.eq(opt)].set_index("schedule").loc[list(SCHEDULES)]
        assert len(part) == 4 and set(part.steps) == {800}
        color = COLORS[opt]
        for y, row in enumerate(part.itertuples()):
            ax.scatter(row.val_mae, y + offset, color=color, s=90, marker=marker, zorder=3)
            ax.text(row.val_mae + .0012, y + offset, number(row.val_mae), va="center", fontsize=13, color=color)
    ax.set_yticks(range(4), list(SCHEDULES.values()))
    ax.set_ylim(3.45, -.45)
    ax.set_xlim(.515, .578)
    ax.set_xlabel("MAE no passo 800 (pontos de nota)", labelpad=12)
    handles = [Line2D([], [], color=COLORS[key], marker=marker, ls="", markersize=8, label=name)
               for key, marker, name in [("muon", "o", "Muon · taxa máxima 0,0316228"), ("adamw", "s", "AdamW · taxa máxima 0,1")]]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55, .875), ncol=2, frameon=False, fontsize=12)
    polish([ax])
    ax.tick_params(axis="y", labelsize=13)
    fig.subplots_adjust(left=.26, right=.94, top=.77, bottom=.23)
    footer(fig, "Cada ponto é um treino completo com uma agenda. As duas cores usam a mesma escala de MAE.\n"
           "Aquecimento + cosseno teve o menor erro nos dois otimizadores nesta triagem.\n"
           "As curvas teóricas de agenda foram retiradas; a taxa efetivamente usada aparece junto dos demais sinais nas páginas 4 e 5.", 2)
    save(pdf, fig, "02_agendas")


def plot_global_signals(pdf, entries, *, page, title, subtitle, note):
    """Uma receita por coluna evita sobrepor três treinos no mesmo gráfico."""
    fig, axes = figure(title, subtitle, (4, 2), size=(14, 10), sharex="col")
    signals = [("val_mse", "Perda MSE\n(pontos²)"), ("grad_global", "Norma do gradiente\nantes do corte"),
               ("theta_global", "Norma dos parâmetros\nantes da atualização"), ("lr", "Taxa efetiva\nno passo (log)")]
    for col, (run_id, data, name, color) in enumerate(entries):
        config = read(FINAL / "logs" / run_id / "config.json")["config"]
        for row, (metric, label) in enumerate(signals):
            ax = axes[row, col]
            ax.plot(data.step, data[metric], color=color, lw=1.7)
            if row == 0:
                ax.plot(data.step, data.train_batch_mse, color="#8793a0", ls="--", lw=1, alpha=.75)
                ax.set_title(name, loc="left", weight="bold", fontsize=13)
            if row == 3:
                if config["optimizer"] == "muon":
                    ax.plot(data.step, data.lr_aux, color=COLORS["adamw"], ls="--", lw=1.4, label="AdamW auxiliar")
                    ax.legend(loc="lower left", fontsize=9, frameon=False)
                ax.set_yscale("log")
                ax.set_xlabel("Passos de treino")
            ax.set_ylabel(label)
            ax.set_xlim(0, config["steps"])
            if config["schedule"] == "warmup_cosine":
                ax.axvline(int(config["steps"] * config["warmup_fraction"]), color="#a4adb6", ls=":", lw=1)
    handles = [Line2D([], [], color="#33465c", lw=1.7, label="Perda de validação (linha cheia)"),
               Line2D([], [], color="#8793a0", ls="--", lw=1.3, label="Perda do lote de treino (tracejada)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, .885), ncol=2, frameon=False, fontsize=11)
    polish(axes)
    fig.subplots_adjust(left=.105, right=.955, top=.79, bottom=.21, hspace=.18, wspace=.4)
    footer(fig, note, page)
    save(pdf, fig, "04_sinais" if page == 4 else "05_finalista_instavel")


def plot_layers(pdf, muon, adamw):
    fig, axes = figure("06 / Quanto cada camada mudou em relação aos seus pesos?",
        "Razão de atualização · Muon escolhido × AdamW finalista · aquecimento + cosseno · 2.400 passos · semente 17",
        (2, 2), sharex=True, sharey=True)
    layers = [("hidden1", "1ª camada oculta · 44 → 32"), ("hidden2", "2ª camada oculta · 32 → 32"),
              ("hidden3", "3ª camada oculta · 32 → 32"), ("head", "Camada de saída · 32 → 1")]
    for ax, (layer, title) in zip(axes.flat, layers):
        for data, opt, style in [(muon, "muon", "-"), (adamw, "adamw", "--")]:
            values = data[f"rho_{layer}"]
            assert (values > 0).all()
            ax.plot(data.step, values, color=COLORS[opt], ls=style, lw=1.7)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_yscale("log")
        ax.axvline(240, color="#a4adb6", ls=":", lw=1)
    for ax in axes[-1]:
        ax.set_xlabel("Passos de treino")
    for ax in axes[:, 0]:
        ax.set_ylabel("‖mudança‖ / ‖parâmetros antes‖ (log)")
    handles = [Line2D([], [], color=COLORS["muon"], lw=2, label="Receita Muon"),
               Line2D([], [], color=COLORS["adamw"], ls="--", lw=2, label="Receita AdamW")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .88), ncol=2, frameon=False, fontsize=12)
    polish(axes)
    fig.subplots_adjust(left=.105, right=.955, top=.79, bottom=.22, hspace=.35, wspace=.2)
    footer(fig, "Razão 0,001 = norma da mudança equivalente a 0,1% da norma anterior; não é a variação de cada peso individual.\n"
           "Receita Muon: matrizes ocultas usam Muon; saída e vieses usam AdamW. As taxas diferem entre receitas.\n"
           "Esta página destaca a medida por camada pedida para comparar Muon e AdamW; gradientes e normas por camada continuam nos logs.", 6)
    save(pdf, fig, "06_camadas")


def plot_unstable(pdf, data):
    fig, axes = figure("05 / Taxa alta: uma tentativa descartada",
        "AdamW sozinho · taxa máxima 0,316228 · 800 passos · semente 17 · tentativa da busca real",
        (4, 1), sharex=True)
    signals = [("val_mse", "Erro na validação\nMSE (pontos²)"),
               ("grad_global", "Norma do\ngradiente"),
               ("theta_global", "Norma dos\nparâmetros"), ("lr", "Taxa usada")]
    for ax, (column, label) in zip(axes, signals):
        ax.plot(data.step, data[column], color="#bb4444", linewidth=1.8)
        ax.set_ylabel(label)
        ax.set_xlim(0, 800)
        ax.axvline(80, color="#9ba6b1", linestyle=":", linewidth=1)
    points = data.loc[data.step.isin([20, 60])]
    axes[0].scatter(points.step, points.val_mse, color="#8e2424", s=30, zorder=3)
    axes[-1].set_xlabel("Passos de treino")
    polish(axes)
    fig.subplots_adjust(left=.105, right=.65, top=.84, bottom=.22, hspace=.22)
    fig.text(.72, .78, "MAE final", fontsize=13, color="#46566a")
    fig.text(.72, .71, number(data.val_mae.iloc[-1]), fontsize=32, weight="bold", color="#bb4444")
    fig.text(.72, .65, "Menor seria melhor.", fontsize=12, color="#46566a")
    fig.text(.72, .53, "O que aconteceu?", fontsize=14, weight="bold", color="#17324a")
    fig.text(.72, .47, "A perda oscilou durante\no aumento da taxa.\n\nMSE no passo 20: 0,560\nMSE no passo 60: 1,068",
             fontsize=12, color="#33465c", va="top", linespacing=1.6)
    fig.text(.72, .27, "Decisão: descartar esta taxa.", fontsize=12, weight="bold", color="#8e2424")
    footer(fig, "O treino completou sem falha numérica. A oscilação é compatível com taxa excessiva neste experimento.\n"
           "Pontilhado: fim do aquecimento. Gradiente medido antes do corte; parâmetros, antes da atualização.", 5)
    save(pdf, fig, "05_finalista_instavel")


def plot_training_pages(pdf, basic, muon, adamw, unstable, chosen_id, adamw_id):
    plot_global_signals(pdf,
        [("baseline_s17", basic, "Adam constante · referência", COLORS["adam"]),
         (chosen_id, muon, "Muon + aquecimento/cosseno · escolhido", COLORS["muon"])],
        page=4, title="04 / Referência e receita escolhida, uma por coluna",
        subtitle="Semente 17 · 2.400 passos · mesma validação · quatro sinais alinhados em cada coluna",
        note="A perda usa MSE; não confundir com o MAE de seleção. O lote muda a cada passo e por isso oscila mais.\n"
             "Muon: linha pontilhada no passo 240 marca o fim do aquecimento. No último gráfico, azul tracejado é a taxa do AdamW auxiliar.\n"
             "Pesos mudando menos no fim são compatíveis com a taxa menor. Normas isoladas não medem a qualidade da previsão.")
    plot_unstable(pdf, unstable)


def generate():
    ASSETS.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(FINAL / "experimentos.csv")
    selection = salvar_resumo()
    chosen = selection["chosen_finalist"]
    baseline = selection["baseline"]
    confirmations = read(FINAL / "receita_congelada.json")["confirmation"]
    adamw = next(item for item in confirmations if item["optimizer"] == "adamw")
    muon_curve, basic_curve, adamw_curve = [curve(key) for key in
        [chosen["run_ids"][0], "baseline_s17", adamw["run_ids"][0]]]
    unstable = curve(UNSTABLE)
    unstable_row = runs.set_index("run_id").loc[UNSTABLE]
    assert unstable_row.phase == "lr" and not unstable_row.diverged
    assert all((r.train_n == 35470 and r.val_n == 1272) for r in runs.itertuples())
    evidence = {"pages": [], "unstable_run": UNSTABLE,
                "unstable_status": "complete; oscilação observada, sem divergência numérica",
                "chosen_run": chosen["run_ids"][0], "baseline_run": "baseline_s17",
                "adamw_run": adamw["run_ids"][0], "training_executed": False}

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.titlesize": 12, "axes.labelsize": 11,
                         "svg.fonttype": "none", "pdf.fonttype": 42}), PdfPages(
            D3 / "04_resultados/painel.pdf",
            metadata={"Title": "Desafio 3 — taxas, agendas, confirmação e sinais",
                      "Author": "Matheus Dantas e Vanessa Dias"}) as pdf:
        # 1. Cinco buscas na mesma escala; a baseline é mostrada em um quadro separado.
        fig, axes = figure("01 / Qual taxa usar em cada otimizador?",
            "Triagem: 800 passos · lote 128 · semente 17 · MAE nos mesmos 1.272 filmes de validação · menor é melhor",
            (2, 3), sharey=True)
        for ax, opt in zip(axes.flat, ["sgd", "nesterov", "adam", "adamw", "muon"]):
            part = runs.loc[runs.phase.eq("lr") & runs.optimizer.eq(opt)]
            part = part.sort_values("lr")
            assert len(part) >= 5 and set(part.steps) == {800} and set(part.seed) == {17}
            best = part.loc[part.val_mae.idxmin()]
            ax.plot(part.lr, part.val_mae, "o-", color=COLORS[opt], ms=5)
            ax.scatter([best.lr], [best.val_mae], marker="*", s=170, c="#e4a526", edgecolors="#533b08", zorder=5)
            ax.set_xscale("log")
            ax.set_ylim(.50, .74)
            ax.set_title(NAMES[opt], loc="left", weight="bold")
            ax.set_xlabel("Taxa máxima")
            if ax in axes[:, 0]:
                ax.set_ylabel("MAE de validação (pontos)")
            ax.text(.05, .93, f"Escolhida: {rate(best.lr)}\nMAE: {number(best.val_mae)}", transform=ax.transAxes,
                    va="top", fontsize=10, bbox=dict(facecolor="white", edgecolor="none", alpha=.9))
            if opt == "adamw":
                ax.scatter([unstable_row.lr], [unstable_row.val_mae], marker="x", s=85, color="#bb4444", zorder=6)
        axes[1, 2].axis("off")
        axes[1, 2].text(.03, .9, "Baseline do protocolo", transform=axes[1, 2].transAxes, va="top", fontsize=15, weight="bold", color=COLORS["adam"])
        axes[1, 2].text(.03, .7, "Adam · taxa constante 0,001\n3 sementes · 2.400 passos\nMAE médio " + number(baseline["mean"]), transform=axes[1, 2].transAxes, va="top", fontsize=13, linespacing=1.7)
        polish(axes)
        fig.subplots_adjust(left=.085, right=.965, top=.85, bottom=.18, hspace=.5, wspace=.2)
        footer(fig, "★ Menor MAE de cada busca. × AdamW 0,316228: tentativa oscilante da própria grade, retomada na página 5.\n"
               "Os cinco otimizadores usam aquecimento + cosseno. A baseline Adam usa taxa constante 0,001.\n"
               "Eixo horizontal logarítmico: distâncias iguais representam fatores iguais. No Muon, AdamW auxiliar tem taxa máxima 0,1.", 1)
        save(pdf, fig, "01_taxas")
        evidence["pages"].append({"page": 1, "runs": runs.loc[runs.phase.eq("lr"), "run_id"].tolist()})

        plot_schedules(pdf, runs)
        evidence["pages"].append({"page": 2, "runs": runs.loc[runs.phase.eq("schedule"), "run_id"].tolist()})

        # 3. Cada ponto individual continua visível, além da média e do desvio.
        recipes = [baseline] + confirmations
        labels = ["Adam\nConstante · baseline", "Muon\nAquecimento + cosseno",
                  "Muon\nCosseno", "AdamW\nAquecimento + cosseno"]
        recipe_colors = [COLORS["adam"], COLORS["muon"], "#7d57ae", COLORS["adamw"]]
        fig, axes = figure("03 / A melhora se repete nas três sementes?",
            "Confirmação: 2.400 passos · lote 128 · sementes 17, 29 e 43 · mesma validação · menor MAE é melhor",
            (1, 2), gridspec_kw={"width_ratios": [1, 1.12]})
        for rec, label, color in zip(recipes, labels, recipe_colors):
            assert np.isclose(np.mean(rec["values"]), rec["mean"])
            assert np.isclose(np.std(rec["values"], ddof=1), rec["std"])
            axes[0].plot([17, 29, 43], rec["values"], "o-", color=color, lw=1.7, label=label.replace("\n", " · "))
        axes[0].set_xticks([17, 29, 43])
        axes[0].set_xlabel("Semente do treino (ordem dos lotes e inicialização)")
        axes[0].set_ylabel("MAE na validação (pontos)")
        axes[0].set_title("Resultados individuais", loc="left", weight="bold")
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="upper center", bbox_to_anchor=(.51, .895), ncol=2, frameon=False, fontsize=10)
        for y, (rec, color) in enumerate(zip(recipes, recipe_colors)):
            axes[1].errorbar(rec["mean"], y, xerr=rec["std"], fmt="o", capsize=6, color=color, ms=7, lw=2)
            axes[1].text(.515, y-.27, f"{number(rec['mean'])} ± {number(rec['std'])}", fontsize=11, color=color, weight="bold")
        axes[1].set_yticks(range(4), labels)
        axes[1].set_ylim(3.65, -.65)
        axes[1].set_xlim(.512, .551)
        axes[1].set_xlabel("MAE médio ± desvio amostral (3 sementes)")
        axes[1].set_title("Resumo da confirmação", loc="left", weight="bold")
        polish(axes)
        fig.subplots_adjust(left=.085, right=.97, top=.79, bottom=.23, wspace=.8)
        footer(fig, f"Ganho pareado = MAE da baseline Adam − MAE do Muon na mesma semente: {number(selection['paired_gain_mean'])} ± {number(selection['paired_gain_std'])} ponto.\n"
               "Muon + aquecimento/cosseno teve a menor média dos finalistas e menor erro que a baseline nas três sementes.\n"
               "O ganho médio supera o desvio dos ganhos; três sementes limitam a evidência. Barras: desvios amostrais, não intervalos de confiança.", 3)
        save(pdf, fig, "03_confirmacao")
        evidence["pages"].append({"page": 3, "runs": [f"baseline_s{s}" for s in [17, 29, 43]] +
                                  [key for item in confirmations for key in item["run_ids"]]})

        plot_training_pages(pdf, basic_curve, muon_curve, adamw_curve, unstable,
                            chosen["run_ids"][0], adamw["run_ids"][0])
        evidence["pages"].append({"page": 4, "runs": ["baseline_s17", chosen["run_ids"][0]]})
        evidence["pages"].append({"page": 5, "runs": [UNSTABLE]})
        plot_layers(pdf, muon_curve, adamw_curve)
        evidence["pages"].append({"page": 6, "runs": [chosen["run_ids"][0], adamw["run_ids"][0]]})

    # O roteiro usa valores e identificadores dos mesmos arquivos que geraram o painel.
    values = {"BASELINE_MAE": number(baseline["mean"]), "MUON_MAE": number(chosen["mean"]),
              "GAIN_MEAN": number(selection["paired_gain_mean"]), "GAIN_STD": number(selection["paired_gain_std"]),
              "UNSTABLE_MAE": number(unstable_row.val_mae), "UNSTABLE_RUN": UNSTABLE,
              "MUON_RUN": chosen["run_ids"][0], "ADAMW_RUN": adamw["run_ids"][0],
              "RHO_PEAK": number(muon_curve.loc[muon_curve.step.eq(240), "rho_global"].iloc[0], 6),
              "RHO_END": number(muon_curve.iloc[-1].rho_global, 6)}
    template = (D3 / "_apoio/recursos/roteiro_painel_template.html").read_text(encoding="utf-8")
    for key, value in values.items():
        template = template.replace("{{" + key + "}}", html.escape(str(value)))
    assert "{{" not in template
    css = (D3 / "_apoio/recursos/estilo.css").read_text(encoding="utf-8")
    template = template.replace("<!-- ESTILO -->", f"<style>{css}</style>")
    (D3 / "02_apresentacao/roteiro_painel.html").write_text(template, encoding="utf-8")
    (D3 / "_apoio/validacoes/painel.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copy2(D3 / "04_resultados/painel.pdf", D3 / "02_apresentacao/painel.pdf")
    print("Painel de 6 páginas e roteiro do painel gerados dos logs existentes; nenhum treino executado.")


if __name__ == "__main__":
    generate()
