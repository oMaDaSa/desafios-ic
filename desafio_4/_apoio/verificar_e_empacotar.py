"""Renderiza os slides, verifica as evidências e monta o ZIP local."""
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "04_resultados"
PRESENTATION = ROOT / "02_apresentacao"
MAE = RESULTS / "rodada_mae"
VOTES = RESULTS / "poucos_votos"
D3 = RESULTS / "comparacao_d3"
FINAL = RESULTS / "final_10_votos"
ACTIVATIONS = RESULTS / "ativacoes"
sys.path.insert(0, str(ROOT.parent / ".tools"))
import pymupdf
from playwright.sync_api import sync_playwright
from verificar_construtor import assert_browser_matches, test_cases
from exportar_construtor import export
from exportar_graficos import export as export_charts
from montar_entrega import package, publish_team, render_evidence


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_source(name, digest):
    current = ROOT / "03_codigo" / name
    history = {
        "treino.py": "treino_pre_ativacoes.py",
        "final_10_votos.py": "final_10_votos_pre_zip_enxuto.py",
        "comparar_ativacoes.py": "comparar_ativacoes_pre_zip_enxuto.py",
    }
    if name in history and sha256(current.read_bytes()).hexdigest() != digest:
        current = ROOT / "_apoio" / "historico" / history[name]
    assert sha256(current.read_bytes()).hexdigest() == digest, name


def verify_runs():
    data = pd.read_csv(RESULTS / "experimentos.csv")
    plan = load(RESULTS / "proveniencia.json")["plano"]
    assert len(data) == 24 and data["execucao"].is_unique
    assert data["passos_concluidos"].eq(plan["passos"]).all()
    assert data["situacao"].eq("complete").all()
    history = ROOT / "_apoio" / "historico" / "trabalho_final_tmdb_rodada_inicial.zip"
    with ZipFile(history) as archive:
        for name, digest in load(RESULTS / "proveniencia.json")["sha256_codigo"].items():
            assert sha256(archive.read(f"trabalho_final_tmdb/03_codigo/{name}")).hexdigest() == digest
    for run in data.itertuples():
        log = RESULTS / "logs" / run.execucao
        final = pd.read_csv(log / "curvas.csv").iloc[-1]
        assert final["step"] == run.passos_concluidos
        assert np.isclose(final["val_mae"], run.mae_validacao, atol=1e-10, rtol=0)
        assert (log / "modelo.pt").exists()
        assert run.parametros == 32 * run.entradas + 2177
    for protocol in ("aleatorio", "temporal"):
        prepared = RESULTS / "dados" / protocol
        metadata = pd.read_csv(prepared / "particoes.csv")
        assert metadata["id"].is_unique
        if protocol == "temporal":
            periods = [metadata.loc[metadata.split.eq(split), "release_date"] for split in ("train", "val", "test")]
            assert periods[0].max() < periods[1].min() <= periods[1].max() < periods[2].min()
        for split in ("train", "val", "test"):
            with np.load(prepared / f"{split}.npz", allow_pickle=False) as array:
                expected = metadata.loc[metadata.split.eq(split), "vote_average"].to_numpy(dtype=np.float32)
                assert np.array_equal(array["y"], expected)
                assert array["x"].shape == (len(expected), len(array["names"]))
                assert np.isfinite(array["x"]).all()
                assert not set(array["names"]) & {"id", "vote_count", "vote_average", "popularity", "revenue"}


def verify_mae():
    provenance = load(MAE / "proveniencia.json")
    plan = provenance["plano"]
    data = pd.read_csv(MAE / "experimentos.csv")
    assert data["execucao"].is_unique and data["situacao"].eq("complete").all()
    for name, digest in provenance["codigo_sha256"].items():
        verify_source(name, digest)
    for name, digest in provenance["dados_sha256"].items():
        folder = MAE if name.startswith("titulos/") else RESULTS
        assert sha256((folder / name).read_bytes()).hexdigest() == digest
    for run in data.itertuples():
        log = MAE / "logs" / run.execucao
        final = pd.read_csv(log / "curvas.csv").iloc[-1]
        assert final["step"] == run.passos_concluidos == plan[run.fase]["passos"]
        assert np.isclose(final["val_mae"], run.mae_validacao, atol=1e-10, rtol=0)
        result = load(log / "resultado.json")
        sizes = (run.entradas, *result["ocultas"], 1)
        assert run.parametros == sum((a + 1) * b for a, b in zip(sizes, sizes[1:]))
        assert (log / "modelo.pt").exists()
    assert len(data[data["fase"].eq("triagem")]) == (
        len(plan["triagem"]["variantes"]) * len(plan["triagem"]["sementes"])
    )
    for _, runs in data.groupby(["fase", "protocolo", "variante"]):
        assert sorted(runs["semente"]) == sorted(plan[runs["fase"].iat[0]]["sementes"])
    original = load(RESULTS / "selecao_validacao.json")
    mae = load(MAE / "selecao.json")
    assert mae["comparacao"]["base"]["sementes"] == original["aleatorio"]["comparacao"]["muon_sem_pessoas"]["por_semente"]
    assert mae["cronologico"]["base"]["sementes"] == original["temporal"]["comparacao"]["muon_sem_pessoas"]["por_semente"]
    test = load(MAE / "teste_retrospectivo.json")
    assert test["aleatorio"]["comparacao"]["base"]["todos"]["mae"] == load(RESULTS / "teste.json")["aleatorio"]["mae"]
    for outcomes in test.values():
        for variant in outcomes["comparacao"].values():
            assert variant["todos"]["filmes"] == variant["1_a_9"]["filmes"] + variant["10_mais"]["filmes"]


def verify_votes():
    settings = load(VOTES / "proveniencia.json")
    for name, digest in settings["codigo_sha256"].items():
        verify_source(name, digest)
    for name, digest in settings["dados_sha256"].items():
        assert sha256((RESULTS / "dados" / "aleatorio" / name).read_bytes()).hexdigest() == digest
    data = pd.read_csv(VOTES / "experimentos.csv")
    assert len(data) == 6 and data["execucao"].is_unique
    assert data["passos_concluidos"].eq(settings["treino"]["passos"]).all()
    assert data["situacao"].eq("complete").all()
    summary = load(VOTES / "validacao.json")
    for run in data.itertuples():
        folder = VOTES / "logs" / run.execucao
        reported = summary["mae"][run.variante]["todos"]["por_semente"][str(run.semente)]
        assert np.isclose(reported, run.mae_validacao, atol=1e-10, rtol=0)
        assert (folder / "modelo.pt").exists() and (folder / "curvas.csv").exists()
    assert (VOTES / "teste.json").exists() == (summary["escolhida"] != "base")


def verify_comparison():
    provenance = load(D3 / "proveniencia.json")
    for name, digest in provenance["codigo_sha256"].items():
        verify_source(name, digest)
    for name, digest in provenance["dados_sha256"].items():
        assert sha256((D3 / "dados" / name).read_bytes()).hexdigest() == digest
    runs = pd.read_csv(D3 / "experimentos.csv")
    assert len(runs) == 9 and runs["execucao"].is_unique
    assert runs["n_treino"].eq(35470).all() and runs["n_validacao"].eq(1272).all()
    assert runs["passos_concluidos"].eq(2400).all()
    for run in runs.itertuples():
        folder = D3 / "logs" / run.execucao
        curve = pd.read_csv(folder / "curvas.csv").iloc[-1]
        assert np.isclose(curve["val_mae"], run.mae_validacao, atol=1e-10, rtol=0)
        assert (folder / "modelo.pt").exists()
    tests = load(D3 / "teste_retrospectivo.json")["mesmos_filmes"]
    rows = pd.read_csv(D3 / "predicoes_pareadas.csv")
    assert len(rows) == 2413 and rows["id"].is_unique
    for year, metrics in tests.items():
        part = rows if year == "combinado" else rows.loc[rows["janela"].eq(year)]
        assert len(part) == metrics["filmes"]
        for name in (key for key in metrics if key not in ("filmes", "mediana_d3")):
            assert np.isclose((part[name] - part["vote_average"]).abs().mean(), metrics[name], atol=1e-8, rtol=0)
    ens = D3 / "media_checkpoints"
    media = load(ens / "validacao.json")
    assert media["hash_codigo"] == sha256((ROOT / "03_codigo" / "media_d3.py").read_bytes()).hexdigest()
    assert media["hash_dados"] == provenance["dados_sha256"]["desenvolvimento.npz"]
    for seed, digest in media["hashes_checkpoints"].items():
        assert sha256((ens / "pesos" / f"s{seed}.pt").read_bytes()).hexdigest() == digest
    assert (ens / "teste_retrospectivo.json").exists() == media["escolhida"]


def verify_final():
    provenance = load(FINAL / "proveniencia.json")
    for name, digest in provenance["codigo_sha256"].items():
        verify_source(name, digest)
    for name, digest in provenance["dados_sha256"].items():
        assert sha256((FINAL / "dados" / name).read_bytes()).hexdigest() == digest
    table = pd.read_csv(FINAL / "experimentos.csv")
    assert len(table) == 7 and table["situacao"].eq("complete").all()
    assert table["passos_concluidos"].eq(2400).all()
    selection = load(FINAL / "selecao.json")
    for protocol in ("aleatorio", "temporal"):
        original = pd.read_csv(RESULTS / "dados" / protocol / "particoes.csv")
        filtered = pd.read_csv(FINAL / "dados" / protocol / "particoes.csv")
        pd.testing.assert_frame_equal(filtered, original.loc[original["vote_count"].ge(10)].reset_index(drop=True))
        counts = load(FINAL / "dados" / protocol / "preprocessamento.json")["particoes"]
        assert all(counts[split]["filmes"] == filtered["split"].eq(split).sum() for split in counts)
        test = load(FINAL / "teste.json")[protocol]
        assert test["filmes"] == counts["test"]["filmes"]
        assert test["execucao"] == f"{protocol}/{selection['escolhida']}/s{selection['semente_teste']}"
    for row in table.itertuples():
        folder = FINAL / "logs" / row.execucao
        curve = pd.read_csv(folder / "curvas.csv").iloc[-1]
        assert np.isclose(curve["val_mae"], row.mae_validacao, atol=1e-10, rtol=0)
        assert (folder / "modelo.pt").is_file()


def verify_activations():
    provenance = load(ACTIVATIONS / "proveniencia.json")
    for name, digest in provenance["codigo_sha256"].items():
        verify_source(name, digest)
    for name, digest in provenance["dados_sha256"].items():
        assert sha256((FINAL / "dados" / "aleatorio" / name).read_bytes()).hexdigest() == digest
    table = pd.read_csv(ACTIVATIONS / "experimentos.csv")
    assert len(table) == 6 and table["situacao"].eq("complete").all()
    assert table["passos_concluidos"].eq(2400).all() and table["parametros"].eq(5313).all()
    summary = load(ACTIVATIONS / "validacao.json")
    for name, rows in table.groupby("ativacao"):
        assert rows["semente"].tolist() == [17, 29, 43]
        assert np.isclose(summary[name]["media"], rows["mae_validacao"].mean(), rtol=0, atol=1e-10)
        for row in rows.itertuples():
            folder = ACTIVATIONS / "logs" / row.execucao
            assert (folder / "modelo.pt").is_file()
            assert np.isclose(pd.read_csv(folder / "curvas.csv").iloc[-1]["val_mae"], row.mae_validacao)
    assert summary["relu"]["por_semente"] == load(FINAL / "selecao.json")["comparacao"]["muon_sem_pessoas"]["por_semente"]


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []
        self.ids = set()

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag == "a" and "href" in attrs:
            self.hrefs.append(attrs["href"])


def verify_plot_cells(slide):
    overflowing = slide.locator(".mae-plot:visible :is(.plot-label, .plot-value)").evaluate_all("""
        cells => cells.filter(cell => {
            const range = document.createRange();
            range.selectNodeContents(cell);
            const text = range.getBoundingClientRect();
            const bounds = cell.getBoundingClientRect();
            return text.left < bounds.left - 1 || text.right > bounds.right + 1;
        }).map(cell => cell.textContent)
    """)
    assert not overflowing, (slide.get_attribute("aria-labelledby"), overflowing)


def verify_interactive_plot(page, topic, preview, width):
    if topic == "treino":
        curve = page.locator("#curve-step")
        label = page.locator("#curve-readout")
        assert "0,5650" in label.inner_text()
        curve.press("Home")
        assert label.inner_text() == "Passo 1 · MAE 0,7269"
        assert page.locator(".slide:visible").get_by_role("heading", name="Como a rede aprendeu").count() == 1
        if width in (1280, 390):
            page.screenshot(path=str(preview / f"curva-interativa-{width}.png"), full_page=True)
        curve.press("End")
        assert "0,5650" in label.inner_text()
        chart = page.locator(".curve-plot")
        chart.click(position={"x": 20, "y": 20})
        assert label.inner_text() == "Passo 1 · MAE 0,7269"
        curve.press("End")
    elif topic == "teste":
        slide = page.locator(".slide:visible")
        panels = (("Por nota real", "faixas", "1,3370"), ("Teste geral", "geral", "0,5845"))
        for option, panel, expected in panels:
            slide.get_by_text(option, exact=True).click()
            visible = slide.locator(".chart-panel:visible")
            assert visible.count() == 1 and visible.get_attribute("data-panel") == panel
            assert expected in visible.inner_text()
            assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
            verify_plot_cells(slide)
            if width in (1280, 390):
                page.screenshot(path=str(preview / f"grafico-{panel}-{width}.png"), full_page=True)
        page.locator("#test-geral").press("ArrowRight")
        assert page.locator(".slide:visible .chart-panel:visible").get_attribute("data-panel") == "faixas"
        page.locator(".slide:visible .chart-options label").first.click()
    page.locator("#next").focus()


def render_and_verify(preview, slide_pdf=None):
    chart_counts = (0, 1, 0, 1, 3, 0, 0, 0, 0)
    documents = [
        PRESENTATION / "apresentacao_trabalho_final.html",
        PRESENTATION / "roteiro.html",
        PRESENTATION / "roteiro_painel.html",
        ROOT / "01_estudo" / "guia_trabalho_final.html",
    ]
    for path in documents:
        source = path.read_text(encoding="utf-8")
        assert "{{" not in source and "\ufffd" not in source and re.search(r"\w\?+\w", source) is None
        links = Links()
        links.feed(source)
        for href in links.hrefs:
            if href.startswith(("http:", "https:")):
                continue
            if href.startswith("#"):
                assert href[1:] in links.ids, (path, href)
            else:
                assert (path.parent / href.split("#")[0]).exists(), (path, href)

    edge = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
    cases = test_cases()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=edge, headless=True)
        page = browser.new_page()
        errors, requests = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: requests.append(request.url) if request.url.startswith("http") else None)
        for width, height in ((1920, 1080), (1740, 1040), (1280, 720), (390, 844), (320, 640)):
            page.set_viewport_size({"width": width, "height": height})
            for path in documents:
                page.goto(path.as_uri())
                assert page.evaluate("document.documentElement.scrollWidth") <= width
                if path == documents[0]:
                    assert page.evaluate("document.querySelector('main').clientWidth === document.documentElement.clientWidth")
                    assert page.locator(".slide:visible").evaluate("(el) => getComputedStyle(el).backgroundColor") == "rgba(0, 0, 0, 0)"
                    if width == 1920:
                        page.screenshot(path=str(preview / "slide-html-1920.png"))
                    for index, expected_charts in enumerate((*chart_counts, 0)):
                        slide = page.locator(".slide:visible")
                        assert slide.count() == 1
                        assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
                        verify_plot_cells(slide)
                        if width >= 1280 and index < len(chart_counts):
                            assert page.evaluate("document.documentElement.scrollHeight") <= height, (width, index + 1)
                        charts = slide.locator(".inline-chart img:visible")
                        assert charts.count() == expected_charts
                        assert charts.evaluate_all("(images) => images.every(img => img.complete && img.naturalWidth > 0)")
                        topic = slide.get_attribute("aria-labelledby")
                        if topic in ("treino", "teste"):
                            verify_interactive_plot(page, topic, preview, width)
                        if 0 < index < len(chart_counts) and width in (1280, 390):
                            page.screenshot(path=str(preview / f"slide-integrado-{index + 1}-{width}.png"), full_page=True)
                        if index < len(chart_counts):
                            page.keyboard.press("ArrowRight")
                    assert page.locator("#next").is_disabled()
                    assert page.locator("#construtor").is_visible()
                    assert_browser_matches(page, cases)
                    page.get_by_role("button", name="Sortear filme").click()
                    assert page.locator("#nota").inner_text() == "—"
                    page.locator('input[name="orcamento"]').fill("")
                    page.locator('input[name="estreia"]').fill("2018-04-15")
                    page.get_by_role("button", name=re.compile("Selecionar gêneros")).click()
                    dialog = page.get_by_role("dialog")
                    assert dialog.is_visible() and page.locator("#generos").is_visible()
                    search = dialog.get_by_role("searchbox")
                    search.fill("acao")
                    dialog.get_by_label("Ação", exact=True).check()
                    assert not dialog.get_by_label("Drama", exact=True).is_visible()
                    dialog.get_by_role("button", name="Concluir").click()
                    assert "28" in page.evaluate("new FormData(document.querySelector('#filme')).getAll('generos')")
                    page.get_by_role("button", name=re.compile("Selecionar produtoras")).click()
                    dialog.get_by_role("button", name="Limpar seleção").click()
                    search.fill("inexistente xyz")
                    assert "Nenhuma opção" in page.locator("#picker-status").inner_text()
                    search.fill("Outra produtora")
                    dialog.get_by_label("Outra produtora", exact=True).check()
                    assert page.evaluate("document.documentElement.scrollWidth") <= width
                    if width in (1920, 390):
                        page.screenshot(path=str(preview / f"selecao-{width}.png"))
                    dialog.get_by_role("button", name="Concluir").click()
                    assert page.evaluate("new FormData(document.querySelector('#filme')).getAll('produtoras')") == ["__outro"]
                    page.get_by_role("button", name="Prever nota").click()
                    assert re.fullmatch(r"-?\d+,\d{2}", page.locator("#nota").inner_text())
                    page.screenshot(path=str(preview / f"construtor-{width}.png"), full_page=True)
                    page.locator("#prev").focus()
                    page.keyboard.press("Home")
                    assert page.locator("#prev").is_disabled()
        assert not errors and not requests, (errors, requests)
        page.set_viewport_size({"width": 1280, "height": 720})
        page.goto(documents[0].as_uri() + "#construtor")
        assert page.locator("#construtor").is_visible()
        static = browser.new_page(java_script_enabled=False)
        static.goto(documents[0].as_uri())
        assert static.locator(".slide:visible").count() == len(chart_counts) + 1
        assert static.locator('#curve-readout').inner_text() == "Passo 2.400 · MAE 0,5650"
        for heading, expected in (("escolha-otimizador", "0,5245"), ("atualizacao", "0,03162"), ("votos", "0,5039"),
                                  ("tamanho-rede", "0,5714"), ("creditos", "9.601")):
            experiment = static.locator(f'.slide[aria-labelledby="{heading}"]')
            assert expected in experiment.inner_text() and not experiment.locator('button, input').count()
        assert "0,5845" in static.locator('.chart-panel[data-default]').inner_text()
        assert static.locator(".inline-chart img:visible").count() == sum(chart_counts)
        static.close()
        page.goto(documents[0].as_uri())
        target_pdf = slide_pdf or PRESENTATION / "slide.pdf"
        core_pdf = page.pdf(print_background=True, prefer_css_page_size=True)
        slide_titles = page.locator(".slide:not(.demo) h1, .slide:not(.demo) h2").all_text_contents()
        browser.close()
    with pymupdf.open(stream=core_pdf, filetype="pdf") as pdf:
        assert len(pdf) == len(slide_titles) == len(chart_counts)
        assert "Construtor" not in pdf[-1].get_text()
        for page_index, expected in (
            (2, ("0,5245", "0,5283", "0,5319", "0,9829", "0,9645")),
            (3, ("0,03162", "0,000316", "0,1", "0,001", "Newton–Schulz")),
            (4, ("0,5650", "MSE")), (5, ("0,5684", "0,6386", "0,7126", "0,5039")), (6, ("0,5714",)),
            (7, ("0,5670", "9.601", "17,0")), (8, ("0,5845", "19,7%")),
        ):
            assert all(value in pdf[page_index].get_text() for value in expected), page_index + 1
        assert tuple(sum(image["width"] / image["height"] > 2.5 for image in p.get_image_info())
                     for p in pdf) == chart_counts
        pdf.set_toc([[1, " ".join(title.split()), i] for i, title in enumerate(slide_titles, 1)])
        for index, page in enumerate(pdf, 1):
            for x0, y0, x1, y1, *_ in page.get_text("blocks"):
                assert 0 <= x0 < x1 <= page.rect.width and 0 <= y0 < y1 <= page.rect.height
            assert len(page.get_text()) > 90
            page.get_pixmap(matrix=pymupdf.Matrix(.85, .85), alpha=False).save(preview / f"slide-{index}.png")
        pdf.save(target_pdf, garbage=3, deflate=True)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, required=True)
    args = parser.parse_args()
    args.preview.mkdir(parents=True, exist_ok=True)
    verify_runs()
    verify_mae()
    verify_votes()
    verify_comparison()
    verify_final()
    verify_activations()
    export()
    render_evidence(args.preview)
    export_charts()
    render_and_verify(args.preview)
    publish_team()
    print(package())
