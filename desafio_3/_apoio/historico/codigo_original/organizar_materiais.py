"""Gera os materiais atuais a partir de resultados salvos; não executa treinos."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import statistics
import sys
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parent
D3 = ROOT.parent
IC = D3.parent
OUT = ROOT / "melhoria_dados"
FINAL = OUT / "protocolo_final"
ASSETS = D3 / "materiais"
DELIVERY = D3 / "entrega"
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
        "MODEL_CODE": snippet(ROOT / "treino.py", "class MLP(", "\n\n@dataclass"),
        "OPTIMIZER_CODE": snippet(ROOT / "treino.py", "    if cfg.optimizer == \"muon\":", "    params = groups("),
        "DURATION_CODE": snippet(ROOT / "melhorar_dados.py", "    for col in numeric:", "    for col in credits:"),
    }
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
    labels = ["Base (43 entradas)", "+ duração", "+ orçamento", "+ estúdios", "+ diretores", "+ elenco", "Treino ≥50 votos"]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 12, "text.color": "#dbe7f6",
                         "axes.labelcolor": "#a4b2c8", "xtick.color": "#a4b2c8", "ytick.color": "#dbe7f6",
                         "axes.edgecolor": "#34435b", "svg.fonttype": "path"}):
        fig, ax = plt.subplots(figsize=(7.1, 2.8), facecolor="#151d2e")
        ax.set_facecolor("#151d2e")
        fig.subplots_adjust(left=.25, right=.88, top=.94, bottom=.20)
        for i, r in enumerate(selection["results"]):
            color = "#34d399" if r["name"] == "duracao" else "#38bdf8"
            ax.errorbar(r["mean"], i, xerr=r["std"], fmt="o", markersize=5, color=color, capsize=3, linewidth=1.4)
            ax.text(1.04, i, num(r["mean"]), va="center", transform=ax.get_yaxis_transform(), fontsize=11, color=color)
        ax.set_yticks(range(7), labels)
        ax.invert_yaxis()
        ax.set_xlim(.518, .577)
        ax.set_xticks([.52, .54, .56])
        ax.set_xticklabels(["0,52", "0,54", "0,56"])
        ax.set_xlabel("MAE médio ± desvio · mesma validação · menor é melhor", fontsize=10)
        ax.grid(axis="x", color="#34435b", alpha=.7)
        ax.tick_params(axis="y", length=0, pad=10)
        for side in ["top", "left", "right"]:
            ax.spines[side].set_visible(False)
        fig.savefig(ASSETS / "ablacoes_slide.svg", metadata={"Date": None})
        plt.close(fig)


def add_current_links():
    # Preserva o conteúdo dos relatos anteriores e aponta uma única entrada atual.
    marker_a = "<!-- MATERIAIS_ATUAIS_START -->"
    marker_b = "<!-- MATERIAIS_ATUAIS_END -->"
    for path in [ROOT / "guia_desafio3.html", ROOT / "apresentacao_desafio3.html",
                 OUT / "guia_tratamento.html", OUT / "apresentacao_desafio3.html"]:
        prefix = "../" if path.parent == ROOT else "../../"
        text = path.read_text(encoding="utf-8")
        if marker_a in text:
            text = text[:text.index(marker_a)] + text[text.index(marker_b) + len(marker_b):]
        notice = (f'{marker_a}<aside class="callout"><b>Relato da rodada anterior.</b> '
                  f'O material de estudo foi consolidado em <a href="{prefix}guia_desafio3.html">guia_desafio3.html</a>; '
                  f'a <a href="{prefix}apresentacao_desafio3.html">apresentação atual</a> segue o estilo dos desafios 1 e 2.'
                  f'</aside>{marker_b}')
        text = text.replace("<main>", "<main>" + notice, 1)
        path.write_text(text, encoding="utf-8")


def generate():
    DELIVERY.mkdir(exist_ok=True)
    ASSETS.mkdir(exist_ok=True)
    values, selection = substitutions()
    for source, destination in [("guia.html", "guia_desafio3.html"), ("apresentacao.html", "apresentacao_desafio3.html")]:
        text = (ROOT / "templates" / source).read_text(encoding="utf-8")
        for key, value in values.items():
            text = text.replace(f"@@{key}@@", value)
        assert not re.search(r"@@[A-Z_]+@@", text), "Token sem preenchimento"
        (D3 / destination).write_text(text, encoding="utf-8")
    plot_slide(selection)
    shutil.copyfile(OUT / "painel.pdf", DELIVERY / "painel.pdf")
    add_current_links()
    print("HTMLs consolidados, figura e painel gerados.")


def export_pdf():
    # Ferramentas já instaladas no workspace; aceita também instalação normal.
    sys.path.insert(0, str(IC / ".tools"))
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 900})
        page.goto((D3 / "apresentacao_desafio3.html").as_uri())
        page.wait_for_load_state("load")
        page.emulate_media(media="print")
        page.pdf(path=str(DELIVERY / "slide.pdf"), width="1600px", height="900px",
                 print_background=True, margin={"top": "0", "right": "0", "bottom": "0", "left": "0"})
        browser.close()
    print("Slide PDF exportado; conferir uma página e ausência de cortes.")


def package():
    target = DELIVERY / "entrega_desafio3.zip"
    files = [D3 / "README.md", D3 / "guia_desafio3.html", D3 / "apresentacao_desafio3.html", D3 / "desafio3-gbc073.pdf", D3 / "historico/README.md"]
    files += [p for directory in [ROOT, ASSETS] for p in directory.rglob("*")
              if p.is_file() and "__pycache__" not in p.parts]
    files += [DELIVERY / "slide.pdf", DELIVERY / "painel.pdf"]
    files += [p for p in DELIVERY.glob("validacao_*.json") if p.name != "validacao_pacote.json"]
    files += [IC / "historico_projeto_tmdb.html", IC / "tmdb/dicas_tratamento_dados.md"]
    files += [IC / f"aulas/aula{n:02d}/aula{n:02d}.pdf" for n in [4, 5, 6]]
    for path in files:
        assert path.is_file(), path
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(set(files)):
            z.write(path, path.relative_to(IC.parent).as_posix())
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(set(files))
        for path in files:
            assert z.read(path.relative_to(IC.parent).as_posix()) == path.read_bytes()
    receipt = {"archive": target.name, "files": len(set(files)), "bytes": target.stat().st_size,
               "sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "zip_crc_passed": True,
               "entrypoint": "ic/desafio_3/README.md", "current_guide": "ic/desafio_3/guia_desafio3.html",
               "current_presentation": "ic/desafio_3/apresentacao_desafio3.html",
               "notes": "Pacote atual; ZIPs históricos e ferramentas locais de revisão não são duplicados."}
    (DELIVERY / "validacao_pacote.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=True))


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
