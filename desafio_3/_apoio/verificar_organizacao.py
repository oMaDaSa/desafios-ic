"""Conferência da reorganização: preservação, links, apresentação e ZIP extraído."""
import ast
import csv
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.parse import unquote, urlsplit
import zipfile

D3 = Path(__file__).resolve().parent.parent
S = D3 / "_apoio"
sys.path.insert(0, str(D3.parent / ".tools"))

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ["href", "src"] and value: self.links.append(value)

def validate():
    report = {}
    records = json.loads((S/"validacoes/migracao.json").read_text(encoding="utf-8"))["arquivos"]
    unchanged = []
    differences = []
    for row in records:
        p = D3/row["depois"]
        assert p.is_file(), p
        if sha(p) == row["sha256_antes"]: unchanged.append(row["depois"])
        else: differences.append(row["depois"])
        if row["depois"].startswith("04_resultados/"):
            assert sha(p) == row["sha256_antes"], ("Evidência alterada", p)
        if row["depois"].endswith(".zip"):
            assert sha(p) == row["sha256_antes"], ("Pacote histórico alterado", p)
    report["arquivos_movidos"] = len(records)
    report["arquivos_preservados_byte_a_byte"] = len(unchanged)
    report["arquivos_com_caminhos_ou_links_adaptados"] = differences
    report["todos_os_resultados_modelos_dados_e_zips_anteriores_inalterados"] = True
    assert not (D3/"desafio3").exists()
    assert len(list((D3/"05_entrega").glob("*"))) == 1

    # O cálculo das transformações e do treino permaneceu igual.
    def functions(path):
        t = ast.parse(path.read_text(encoding="utf-8"))
        return {n.name:n for n in t.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    old = functions(S/"historico/codigo_original/treino.py")
    new = functions(D3/"03_codigo/treino.py")
    for name in old:
        if name == "train":
            for tree in [old[name], new[name]]:
                tree.body = [node for node in tree.body if not (
                    isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "command")]
        assert ast.dump(old[name]) == ast.dump(new[name]), name
    old = functions(S/"historico/codigo_original/melhorar_dados.py")
    new = functions(D3/"03_codigo/melhorar_dados.py")
    for name in ["fit_features", "transform", "development_frame", "prepare_variant"]:
        assert ast.dump(old[name]) == ast.dump(new[name]), name
    report["funcoes_numericas_e_preparacao_identicas"] = True

    broken = []
    checked = 0
    pages = [D3/"01_estudo/guia_desafio3.html", D3/"02_apresentacao/apresentacao_desafio3.html",
             D3.parent/"historico_projeto_tmdb.html"] + list((S/"historico/documentos").rglob("*.html"))
    for p in pages:
        parser = Links()
        parser.feed(p.read_text(encoding="utf-8"))
        for link in parser.links:
            url = urlsplit(link)
            if url.scheme or url.netloc or not url.path: continue
            target = (p.parent/unquote(url.path)).resolve()
            checked += 1
            if not target.exists(): broken.append({"pagina": str(p), "link": link})
    report["links_locais_conferidos"] = checked
    report["links_quebrados"] = broken
    assert not broken, json.dumps(broken, ensure_ascii=True)

    temp = Path(tempfile.mkdtemp(prefix="ic-d3-organizacao-"))
    report["pasta_temporaria_revisao"] = str(temp)
    from playwright.sync_api import sync_playwright
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path="C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", headless=True)
        page = browser.new_page(viewport={"width":1600,"height":900})
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        layouts = []
        for p in pages[:2]:
            for width in [1600, 390]:
                page.set_viewport_size({"width":width,"height":900})
                page.goto(p.as_uri())
                page.wait_for_load_state("load")
                state = page.evaluate("""() => ({
                    body: document.documentElement.scrollWidth,
                    width: innerWidth,
                    images: Array.from(document.images).every(i=>i.complete && i.naturalWidth>0)
                })""")
                assert state["body"] <= width + 1, (p, state)
                assert state["images"], p
                layouts.append({"pagina":p.name,"largura":width,**state})
            if p.parent.name == "02_apresentacao":
                page.set_viewport_size({"width":1600,"height":1100})
                page.screenshot(path=str(temp/"apresentacao.png"), full_page=True)
                page.locator("[data-fullscreen]").last.click()
                page.wait_for_timeout(300)
                assert page.evaluate("!!document.fullscreenElement")
                page.evaluate("document.exitFullscreen()")
        assert not errors, errors
        browser.close()
    report["html_layouts"] = layouts
    report["javascript_sem_erros"] = True

    import pymupdf
    counts = {}
    for name, expected in [("02_apresentacao/slide.pdf",1), ("04_resultados/painel.pdf",10)]:
        doc = pymupdf.open(D3/name)
        assert len(doc) == expected
        counts[name] = len(doc)
        if expected == 1: doc[0].get_pixmap(matrix=pymupdf.Matrix(1,1)).save(temp/"slide_pdf.png")
        doc.close()
    report["paginas_pdf"] = counts
    with zipfile.ZipFile(D3/"05_entrega/desafio3.zip") as z:
        for n in z.namelist():
            assert (temp/n).resolve().is_relative_to(temp)
        z.extractall(temp)
    pack = temp/"desafio3"
    with (pack/"experimentos.csv").open(encoding="utf-8", newline="") as f: rows = list(csv.DictReader(f))
    assert len(rows) == 126
    for row in rows:
        cfg = pack/row["config_path"]
        data = pack/row["dados_path"]
        meta = json.loads(cfg.read_text(encoding="utf-8"))
        assert sha(data/"dataset.npz") == meta["dataset_npz_sha256"]
        assert sha(cfg.parent.parent/"codigo"/("treino_"+meta["source_sha256"]+".py")) == meta["source_sha256"]
        assert (cfg.parent/"curvas.csv").exists()
    result = subprocess.run([sys.executable, "-X", "utf8", "reproduzir.py", "--out", str(temp/"replica")],
                            cwd=pack, env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"}, check=True, capture_output=True, text=True, encoding="utf-8")
    print(result.stdout, flush=True)
    receipt = json.loads((temp/"replica/verificacao.json").read_text(encoding="utf-8"))
    for key in ["curvas_identicas_byte_a_byte","metricas_identicas","inicializacao_identica","lotes_identicos"]:
        assert receipt[key], receipt
    import torch
    original = torch.load(pack/"logs/final/confirm_adamw_warmup_cosine_s17/modelo.pt", weights_only=True)
    replica = torch.load(temp/"replica/logs/replica/modelo.pt", weights_only=True)
    assert all(torch.equal(v, replica["model"][k]) for k,v in original["model"].items())
    report["reproducao_zip"] = receipt
    report["pesos_reproduzidos_identicos"] = True
    report["zip_126_linhas_com_dados_codigo_e_configuracao_validos"] = True
    report["status"] = "passed"
    (S/"validacoes/organizacao.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status":"passed","links":checked,"temp":str(temp),"diferencas":differences}, ensure_ascii=True), flush=True)

if __name__ == "__main__":
    validate()

