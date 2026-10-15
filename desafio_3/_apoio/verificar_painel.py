"""Confere saídas do painel: dados, PDF, links, layout offline e ZIP; não treina."""
import csv
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import sys
import tempfile
from urllib.parse import unquote, urlsplit
import zipfile

import numpy as np
import pandas as pd

D3 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(D3.parent / ".tools"))
import pymupdf
from playwright.sync_api import sync_playwright


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []
        self.anchors = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if value and key in ("href", "src"):
                self.targets.append(value)
            if key == "id":
                self.anchors.add(value)


def verify():
    final = D3 / "04_resultados/rodada_duracao_completa/protocolo_final"
    manifest = json.loads((D3 / "_apoio/validacoes/painel.json").read_text(encoding="utf-8"))
    runs = pd.read_csv(final / "experimentos.csv").set_index("run_id")
    used = {key for page in manifest["pages"] for key in page["runs"]}
    assert manifest["unstable_run"] in used
    assert "diagnostico_adam_lr1_s17" not in used
    for key in used:
        data = pd.read_csv(final / "logs" / key / "curvas.csv")
        assert data.step.iloc[-1] == runs.loc[key, "steps_completed"]
        assert np.isclose(data.val_mae.iloc[-1], runs.loc[key, "val_mae"], rtol=0, atol=1e-12)
    selection = json.loads((final.parent / "finalista_muon/resumo.json").read_text(encoding="utf-8"))
    assert np.isclose(runs.loc[selection["chosen_finalist"]["run_ids"], "val_mae"].mean(),
                      selection["chosen_finalist"]["mean"])

    review = Path(tempfile.mkdtemp(prefix="d3-painel-revisao-"))
    pdf_path = D3 / "04_resultados/painel.pdf"
    doc = pymupdf.open(pdf_path)
    assert len(doc) == 6
    pdf_text = "\n".join(page.get_text() for page in doc)
    assert "Diagnóstico: Adam" not in pdf_text and "0,316228" in pdf_text
    for expected in ("SGD com Nesterov", "Aquecimento + cosseno", "0,5245", "0,5319", "0,0045", "Razão de atualização"):
        assert expected in pdf_text, expected
    for i, page in enumerate(doc):
        for block in page.get_text("blocks"):
            assert block[0] >= 0 and block[1] >= 0 and block[2] <= page.rect.width and block[3] <= page.rect.height, (i+1, block)
        page.get_pixmap().save(review / f"painel_{i+1}.png")
    doc.close()

    path = D3 / "02_apresentacao/roteiro_painel.html"
    source = path.read_text(encoding="utf-8")
    assert "{{" not in source and "\ufffd" not in source and "??" not in source
    parser = Links()
    parser.feed(source)
    checked = 0
    for target in parser.targets:
        link = urlsplit(target)
        if link.scheme or link.netloc:
            continue
        if not link.path:
            assert unquote(link.fragment) in parser.anchors, target
        else:
            assert (path.parent / unquote(link.path)).resolve().exists(), target
        checked += 1
    layouts = []
    errors, external = [], []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", headless=True)
        context = browser.new_context(java_script_enabled=False)
        page = context.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: external.append(request.url) if request.url.startswith(("http:", "https:")) else None)
        for width in (1440, 390):
            page.set_viewport_size({"width": width, "height": 1000})
            page.goto(path.as_uri(), wait_until="load")
            page.screenshot(path=str(review / f"roteiro_{width}.png"))
            for opened in (False, True):
                page.evaluate("state => document.querySelectorAll('details').forEach(d => d.open = state)", opened)
                state = page.evaluate("""() => ({width: innerWidth, content: document.documentElement.scrollWidth,
                    images: [...document.images].every(i => i.complete && i.naturalWidth > 0)})""")
                assert state["content"] <= width + 1 and state["images"], state
                layouts.append({"width": width, "details_open": opened, **state})
        browser.close()
    assert not errors and not external, (errors, external)

    with zipfile.ZipFile(D3 / "05_entrega/desafio3.zip") as z:
        assert z.testzip() is None
        assert z.read("desafio3/painel.pdf") == pdf_path.read_bytes()
        selected = manifest["pages"][3]["runs"] + manifest["pages"][4]["runs"]
        signals = pd.concat([pd.read_csv(io.BytesIO(z.read(f"desafio3/logs/final/{key}/curvas.csv"))).assign(execucao=key)
                             for key in selected], ignore_index=True)
        assert set(signals.execucao) == set(manifest["pages"][3]["runs"] + manifest["pages"][4]["runs"])
        for run_id, data in signals.groupby("execucao"):
            original = pd.read_csv(final / "logs" / run_id / "curvas.csv")
            assert np.array_equal(data.step.to_numpy(), original.step.to_numpy())
            for col in original.select_dtypes(include=np.number).columns:
                assert np.allclose(data[col], original[col], rtol=0, atol=1e-12), (run_id, col)
        assert len(list(csv.DictReader(io.StringIO(z.read("desafio3/experimentos.csv").decode("utf-8"))))) == 67
    result = {"status": "passed", "runs_checked": len(used), "pdf_pages": 6,
              "pdf_text_within_pages": True, "links_checked": checked, "offline_without_javascript": True,
              "layouts": layouts, "zip_panel_identical": True, "zip_signal_rows": len(signals),
              "zip_all_67_executions_preserved": True, "review_images": str(review), "training_executed": False}
    (D3 / "_apoio/validacoes/revisao_painel.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    verify()
