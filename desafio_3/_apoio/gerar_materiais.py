"""Gera os materiais atuais a partir de resultados salvos; não executa treinos."""
import argparse
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import sys
import textwrap
import zipfile

SUPPORT = Path(__file__).resolve().parent
D3 = SUPPORT.parent
CODE = D3 / "03_codigo"
ROOT = D3 / "04_resultados/rodada_inicial"
IC = D3.parent
OUT = D3 / "04_resultados/rodada_tratada"
FINAL = OUT / "protocolo_final"
ASSETS = SUPPORT / "recursos"
DELIVERY = D3 / "02_apresentacao"
OPT_NAMES = {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD + momento",
             "nesterov": "SGD + Nesterov", "muon": "Muon + AdamW"}
SCHEDULE_NAMES = {"warmup_cosine": "warmup + cosseno", "constant": "constante",
                  "cosine": "cosseno", "step": "degraus"}
LABELS = {"base": "Gênero + idioma + data", "duracao": "Base + duração",
          "producao": "Duração + orçamento", "estudios": "Duração + estúdios",
          "diretores": "Duração + diretores", "elenco": "Duração + elenco",
          "votos50_treino": "Duração; treino com ≥50 votos"}
DECISIONS = {"base": "Controle original", "duracao": "Mantido: ganho nas três sementes",
             "producao": "Vantagem pequena e incerta", "estudios": "Pior que duração",
             "diretores": "Sem ganho consistente", "elenco": "Boa semente, maior dispersão",
             "votos50_treino": "Sem ganho; menor cobertura de treino"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def num(value, digits=4):
    return f"{float(value):.{digits}f}".replace(".", ",")


def table(headers, data, selected=None, caption=None):
    body = ['<div class="table-wrap"><table>']
    if caption:
        body.append(f"<caption>{html.escape(caption)}</caption>")
    body.append("<thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in headers) + "</tr></thead><tbody>")
    for i, row in enumerate(data):
        cls = ' class="selected"' if i == selected else ""
        body.append(f"<tr{cls}>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>")
    return "".join(body) + "</tbody></table></div>"


def link(path, label):
    path = path.replace("desafio3/melhoria_dados/", "../04_resultados/rodada_tratada/")
    path = path.replace("desafio3/", "../04_resultados/rodada_inicial/")
    return f'<a href="{html.escape(path)}">{html.escape(label)}</a>'


def snippet(file, start, stop):
    source = file.read_text(encoding="utf-8")
    return html.escape(textwrap.dedent(source[source.index(start):source.index(stop, source.index(start))]).strip())


def substitutions():
    old = read(ROOT / "resumo_resultados.json")
    stats = read(OUT / "resumo_melhoria.json")
    selection = read(OUT / "selecao_atributos.json")
    frozen = read(FINAL / "receita_congelada.json")
    fresh = read(OUT / "teste_2026.json")
    window = read(OUT / "janela_secundaria.json")
    runtime = read(FINAL / "dados/preprocessamento.json")["numeric"]["runtime"]
    stress = rows(FINAL / "logs/diagnostico_adam_lr1_s17/curvas.csv")[0]
    base = rows(FINAL / "logs/baseline_s17/curvas.csv")[0]
    chosen = rows(FINAL / "logs" / frozen["test_run_id"] / "curvas.csv")
    gain = stats["gain_over_original"]
    data_gain = stats["gain_data_only"]
    opt_gain = stats["gain_optimizer_new_baseline"]
    marginal = stats["gain_over_fixed_recipe_with_duration"]
    values = {
        "OLD_MEAN": num(old["selected_mean"]), "OLD_STD": num(old["selected_std"]),
        "DURATION_MEAN": num(selection["selected"]["mean"]),
        "NEW_MEAN": num(stats["new_validation_mae"]), "NEW_STD": num(stats["new_validation_std"]),
        "TOTAL_GAIN": num(gain["mean"]), "TOTAL_GAIN_STD": num(gain["std"]),
        "GAIN_PCT": num(stats["relative_reduction_pct"], 2),
        "DATA_GAIN": num(data_gain["mean"]), "DATA_GAIN_STD": num(data_gain["std"]),
        "OPT_GAIN": num(opt_gain["mean"]), "OPT_GAIN_STD": num(opt_gain["std"]),
        "MARGINAL_GAIN": num(marginal["mean"]), "MARGINAL_STD": num(marginal["std"]),
        "TEST_OLD": num(fresh["scores"]["original"]["mae"]), "TEST_NEW": num(fresh["scores"]["tratada"]["mae"]),
        "BASELINE_OLD": num(old["baseline_mean"]), "BASELINE_OLD_STD": num(old["baseline_std"]),
        "LOG_MEAN": num(runtime["log_mean"], 6), "LOG_STD": num(runtime["log_std"], 6),
        "LOG_MEAN_RAW": str(runtime["log_mean"]), "LOG_STD_RAW": str(runtime["log_std"]),
        "WINDOW_OLD": num(window["base"]["mean"]), "WINDOW_NEW": num(window["treated"]["mean"]),
        "PAIRED_VALUES": "; ".join(num(v) for v in gain["values"]),
        "BASE_RHO": num(base["rho_global"], 5), "STRESS_RHO": num(stress["rho_global"], 3),
        "STRESS_GRAD": num(stress["grad_global"], 3), "STRESS_MSE": num(stress["val_mse"], 1),
        "CHOSEN_FIRST_MSE": num(chosen[0]["val_mse"]), "CHOSEN_LAST_MSE": num(chosen[-1]["val_mse"]),
        "CHOSEN_FIRST_THETA": num(chosen[0]["theta_global"], 2), "CHOSEN_LAST_THETA": num(chosen[-1]["theta_global"], 2),
        "MODEL_CODE": snippet(CODE / "treino.py", "class MLP(", "\n\n@dataclass"),
        "OPTIMIZER_CODE": snippet(CODE / "treino.py", "    if cfg.optimizer == \"muon\":", "    params = groups("),
        "DURATION_CODE": snippet(CODE / "melhorar_dados.py", "    for col in numeric:", "    for col in credits:"),
        "FILTER_CODE": snippet(CODE / "treino.py", "    frame = raw.sort_values", "    frame = frame.sort_values"),
        "SPLIT_CODE": snippet(CODE / "treino.py", "    frame[\"split\"] = np.where", "    assert frame.id.is_unique"),
        "TRANSFORM_CODE": snippet(CODE / "melhorar_dados.py", "    for col,s in state[\"numeric\"].items():", "    for col,s in state[\"credits\"].items():"),
        "LOSS_CODE": snippet(CODE / "treino.py", "        idx = order[", "        if not torch.isfinite(loss):"),
        "UPDATE_CODE": snippet(CODE / "treino.py", "        if cfg.clip_norm > 0:", "        completed = step"),
        "METRICS_CODE": snippet(CODE / "treino.py", "def metrics(", "\n\ndef norm("),
    }
    # Exemplos escolhidos por regra fixa, sem inferência nem alteração do teste.
    predictions = rows(OUT / "predicoes_2026.csv")
    ordered = sorted(predictions, key=lambda r: (float(r["absolute_error_tratada"]), int(r["id"])))
    examples = [("Menor erro", ordered[0]), ("Erro central (mediana)", ordered[(len(ordered)-1)//2]),
                ("Maior erro", ordered[-1])]
    values["EXAMPLE_TABLE"] = table(["Seleção", "Filme", "Nota observada", "Previsão", "Erro"],
        [[label, html.escape(r["title"]), num(r["vote_average_target"], 3),
          num(r["prediction_tratada"], 3), num(r["absolute_error_tratada"], 3)] for label, r in examples])
    values["TEST_CONSTANT"] = num(predictions[0]["prediction_mediana"], 3)
    values["TEST_MEDIAN_MAE"] = num(fresh["scores"]["mediana"]["mae"])
    values["TEST_GAIN_PCT"] = num(100*(1-fresh["scores"]["tratada"]["mae"]/fresh["scores"]["mediana"]["mae"]), 1)
    for key, threshold in [("WITHIN_HALF", .5), ("WITHIN_ONE", 1)]:
        count = sum(float(r["absolute_error_tratada"]) <= threshold for r in predictions)
        values[key] = f"{count} de {len(predictions)} ({num(100*count/len(predictions), 1)}%)"
    example = min((r for r in predictions if float(r["vote_count"]) >= 100 and float(r["runtime"]) > 0),
                  key=lambda r: (r["release_date"], int(r["id"])))
    raw_path = IC / "tmdb" / example["source"]
    original = next(r for r in read(ROOT / "dados/auditoria.json")["files"] if r["file"] == raw_path.name)
    assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == original["sha256"], "CSV do exemplo mudou desde os experimentos"
    # A reprodução dos documentos precisa apenas da linha usada como exemplo.
    raw = rows(raw_path)[int(example["source_row"])]
    assert raw["id"] == example["id"]
    state = read(FINAL / "dados/preprocessamento.json")
    year, month, _ = map(int, raw["release_date"].split("-"))
    values.update({"FILM_TITLE": html.escape(raw["title"]), "FILM_ID": raw["id"],
                   "FILM_SOURCE": raw_path.name, "FILM_ROW": str(int(example["source_row"])+2),
                   "FILM_DATE": raw["release_date"], "FILM_GENRES": html.escape(raw["genre_ids"]),
                   "FILM_LANG": raw["original_language"], "FILM_MINUTES": raw["runtime"],
                   "FILM_VOTES": raw["vote_count"], "FILM_TARGET": num(raw["vote_average"], 3),
                   "FILM_PREDICTION": num(example["prediction_tratada"], 3),
                   "FILM_ERROR": num(example["absolute_error_tratada"], 3),
                   "FILM_YEAR_Z": num((year-state["year_mean"])/state["year_std"], 3),
                   "FILM_MONTH_SIN": num(math.sin(2*math.pi*month/12), 3),
                   "FILM_MONTH_COS": num(math.cos(2*math.pi*month/12), 3),
                   "FILM_DURATION_Z": num((math.log1p(float(raw["runtime"]))-runtime["log_mean"])/runtime["log_std"], 3),
                   "TARGET_MEAN": num(state["target_mean"], 4),
                   "FILM_NETWORK_OUTPUT": num(float(example["prediction_tratada"])-state["target_mean"], 3)})
    ablations = []
    for r in selection["results"]:
        evidence = link(f'desafio3/{r["folder"]}/resumo.json', "Ver execução")
        ablations.append([LABELS[r["name"]], str(r["n_features"]), f'{num(r["mean"])} ± {num(r["std"])}',
                          DECISIONS[r["name"]], evidence])
    values["ABLATION_TABLE"] = table(["Representação", "Entradas", "MAE ± desvio", "Decisão", "Evidência"], ablations, 1)
    best = read(FINAL / "selecao_taxas.json")
    lr_data = []
    for opt in ["sgd", "nesterov", "adam", "adamw", "muon"]:
        r = best[opt]
        lr_data.append([OPT_NAMES[opt], num(r["config"]["lr"], 8), num(r["val_mae"]),
                        link(f'desafio3/melhoria_dados/protocolo_final/logs/{r["run_id"]}/config.json', "Configuração")])
    values["LR_TABLE"] = table(["Otimizador", "Melhor taxa máxima", "MAE em 800 passos", "Evidência"], lr_data,
                              caption="Triagem final: warmup + cosseno, uma semente, 800 passos; não é confirmação.")
    final_runs = rows(FINAL / "experimentos.csv")
    baseline = [float(r["val_mae"]) for r in final_runs if r["phase"] == "baseline"]
    conf = [["Adam constante 0,001 (baseline com duração)", num(statistics.mean(baseline)),
             num(statistics.stdev(baseline)), " / ".join(num(v) for v in baseline)]]
    for r in frozen["confirmation"]:
        conf.append([OPT_NAMES[r["optimizer"]] + " · " + SCHEDULE_NAMES[r["schedule"]],
                     num(r["mean"]), num(r["std"]), " / ".join(num(v) for v in r["values"])])
    values["CONFIRMATION_TABLE"] = table(["Receita", "Média", "Desvio", "Sementes 17 / 29 / 43"], conf, 1,
                                         "Confirmação: 45 entradas, 2.400 passos, lote 128.")
    values["BASELINE_NEW"] = num(statistics.mean(baseline))
    values["BASELINE_NEW_STD"] = num(statistics.stdev(baseline))
    test_names = {"original": "Original: AdamW constante, 43 entradas",
                  "tratada": "Tratada: AdamW + warmup, 45 entradas", "mediana": "Mediana do treino"}
    values["TEST_TABLE"] = table(["Receita congelada", "MAE", "RMSE"],
                                [[test_names[k], num(s["mae"]), num(s["rmse"])] for k, s in fresh["scores"].items()])
    runs = rows(OUT / "experimentos.csv")
    assert len(runs) == 75
    values["RUN_TABLE"] = table(["Execução", "Fase", "Otimizador", "Taxa", "Agenda", "Semente", "Passos", "MAE"],
        [[link(f'desafio3/{r["folder"]}/logs/{r["run_id"]}/config.json', r["run_id"]), r["phase"],
          OPT_NAMES[r["optimizer"]], f'{float(r["lr"]):.7g}', SCHEDULE_NAMES[r["schedule"]],
          r["seed"], r["steps"], num(r["val_mae"])] for r in runs])
    return values, selection


def plot_slide(selection):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frozen = read(FINAL / "receita_congelada.json")
    baseline = [float(r["val_mae"]) for r in rows(FINAL / "experimentos.csv") if r["phase"] == "baseline"]
    comparisons = [{"mean": statistics.mean(baseline), "std": statistics.stdev(baseline), "selected": False}]
    comparisons += [{**r, "selected": r["optimizer"] == "adamw"} for r in frozen["confirmation"]]
    labels = ["Adam constante (referência)", "AdamW + aquecimento", "Muon + aquecimento", "Muon constante"]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 12, "text.color": "#dbe7f6",
                         "axes.labelcolor": "#a4b2c8", "xtick.color": "#a4b2c8", "ytick.color": "#dbe7f6",
                         "axes.edgecolor": "#34435b", "svg.fonttype": "path"}):
        fig, ax = plt.subplots(figsize=(7.1, 2.8), facecolor="#151d2e")
        ax.set_facecolor("#151d2e")
        fig.subplots_adjust(left=.36, right=.87, top=.92, bottom=.23)
        for i, r in enumerate(comparisons):
            color = "#34d399" if r["selected"] else "#38bdf8"
            ax.errorbar(r["mean"], i, xerr=r["std"], fmt="o", markersize=5, color=color, capsize=3, linewidth=1.4)
            ax.text(1.04, i, num(r["mean"]), va="center", transform=ax.get_yaxis_transform(), fontsize=11, color=color)
        ax.set_yticks(range(4), labels)
        ax.invert_yaxis()
        ax.set_xlim(.519, .563)
        ax.set_xticks([.52, .54, .56])
        ax.set_xticklabels(["0,52", "0,54", "0,56"])
        ax.set_xlabel("Erro médio (MAE) ± desvio · 3 sementes · menor é melhor", fontsize=10)
        ax.grid(axis="x", color="#34435b", alpha=.7)
        ax.tick_params(axis="y", length=0, pad=10)
        for side in ["top", "left", "right"]:
            ax.spines[side].set_visible(False)
        fig.savefig(ASSETS / "treinos_slide.svg", metadata={"Date": None})
        plt.close(fig)


def generate():
    DELIVERY.mkdir(exist_ok=True)
    ASSETS.mkdir(exist_ok=True)
    values, selection = substitutions()
    for source, destination in [("guia.html", "01_estudo/guia_desafio3.html"), ("apresentacao.html", "02_apresentacao/apresentacao_desafio3.html")]:
        text = (SUPPORT / "templates" / source).read_text(encoding="utf-8")
        for key, value in values.items():
            text = text.replace(f"@@{key}@@", value)
        assert not re.search(r"@@[A-Z_]+@@", text), "Token sem preenchimento"
        (D3 / destination).write_text(text, encoding="utf-8")
    plot_slide(selection)
    print("Guia, apresentação e figura gerados a partir dos resultados salvos; painel experimental preservado.")


def export_pdf():
    # Ferramentas já instaladas no workspace; aceita também instalação normal.
    sys.path.insert(0, str(IC / ".tools"))
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 900})
        page.goto((D3 / "02_apresentacao/apresentacao_desafio3.html").as_uri())
        page.wait_for_load_state("load")
        page.emulate_media(media="print")
        page.pdf(path=str(DELIVERY / "slide.pdf"), width="1600px", height="900px",
                 print_background=True, margin={"top": "0", "right": "0", "bottom": "0", "left": "0"})
        browser.close()
    # O HTML usa a organização do projeto; no PDF, o painel acompanha o slide.
    import pymupdf
    pdf_path = DELIVERY / "slide.pdf"
    with pymupdf.open(pdf_path) as document:
        links_updated = 0
        for sheet in document:
            for link in sheet.get_links():
                target = link.get("uri", link.get("file", "")).replace("\\", "/")
                if target.endswith("/painel.pdf") or target == "painel.pdf":
                    sheet.delete_link(link)
                    sheet.insert_link({"kind": pymupdf.LINK_URI, "from": link["from"],
                                       "uri": "painel.pdf"})
                    links_updated += 1
        assert links_updated == 1, f"Esperado um link para o painel; encontrados {links_updated}"
        rendered = document.tobytes(garbage=4, deflate=True)
    pdf_path.write_bytes(rendered)
    shutil.copy2(D3 / "04_resultados/painel.pdf", DELIVERY / "painel.pdf")
    print("Slide PDF exportado com link relativo para painel.pdf; conferir uma página e ausência de cortes.")


def package():
    from empacotar import package as build
    build()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="Exporta slide via Playwright e Edge local")
    parser.add_argument("--pacote", action="store_true", help="Empacota os arquivos atuais")
    args = parser.parse_args()
    # Empacotar após a revisão não reescreve os arquivos cujos hashes foram conferidos.
    if not args.pacote or args.pdf:
        generate()
    if args.pdf:
        export_pdf()
    if args.pacote:
        package()
