"""Confere o slide único, roteiro em dupla e sua abertura offline; não treina."""
import json
from pathlib import Path
import sys
import tempfile
from urllib.parse import unquote, urlsplit
import zipfile

D3 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(D3.parent / ".tools"))
import pymupdf
from playwright.sync_api import sync_playwright
from verificar_painel import Links


def verify():
    out = Path(tempfile.mkdtemp(prefix="d3-apresentacao-revisao-"))
    files = [D3 / "02_apresentacao" / name for name in
             ("apresentacao_desafio3.html", "roteiro_desafio3.html")]
    checked = 0
    for path in files:
        source = path.read_text(encoding="utf-8")
        assert "{{" not in source and "\ufffd" not in source and "??" not in source
        links = Links()
        links.feed(source)
        for target in links.targets:
            url = urlsplit(target)
            if url.scheme or url.netloc:
                continue
            if url.path:
                assert (path.parent / unquote(url.path)).resolve().exists(), target
            else:
                assert unquote(url.fragment) in links.anchors, target
            checked += 1
    errors, external, layouts = [], [], []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", headless=True)
        page = browser.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: external.append(request.url) if request.url.startswith(("http:", "https:")) else None)
        for path in files:
            for width in (1600, 390):
                page.set_viewport_size({"width": width, "height": 1000})
                page.goto(path.as_uri(), wait_until="load")
                state = page.evaluate("() => ({width: innerWidth, content: document.documentElement.scrollWidth})")
                assert state["content"] <= width + 1, (path, state)
                layouts.append({"file": path.name, **state})
                page.screenshot(path=str(out / f"{path.stem}_{width}.png"), full_page=True)
            if path == files[0]:
                assert page.locator("pre").count() == 1
                code = page.locator("pre").inner_text()
                assert "alvo = y - y_mean" in code and "loss = (model(x) - alvo).square().mean()" in code
                page.set_viewport_size({"width": 1600, "height": 900})
                page.emulate_media(media="print")
                box = page.locator(".sheet").bounding_box()
                assert box["height"] <= 900 and box["width"] <= 1600, box
                page.emulate_media(media="screen")
            else:
                speakers = page.evaluate(r"""() => [...document.querySelectorAll('.speaker-block')].map(s => ({
                    name: s.id,
                    seconds: [...s.querySelectorAll('[data-seconds]')].reduce((n,e) => n+Number(e.dataset.seconds),0),
                    words: [...s.querySelectorAll('.cue-speech')].map(e => e.textContent).join(' ').trim().split(/\s+/).length
                }))""")
                assert [s["seconds"] for s in speakers] == [90, 90], speakers
                page.locator('[data-cues="open"]').click()
                assert page.locator(".talk-cue[open]").count() == page.locator(".talk-cue").count()
                state = page.evaluate("() => document.documentElement.scrollWidth")
                assert state <= 391, state
                page.locator('[data-cues="close"]').click()
                assert page.locator(".talk-cue[open]").count() == 0
        context = browser.new_context(java_script_enabled=False)
        offline = context.new_page()
        for path in files:
            offline.goto(path.as_uri(), wait_until="load")
            assert offline.locator("h1").is_visible()
        browser.close()
    assert not errors and not external, (errors, external)
    pdf = D3 / "02_apresentacao/slide.pdf"
    with pymupdf.open(pdf) as doc:
        assert len(doc) == 1
        page = doc[0]
        panel_links = [link for link in page.get_links()
                       if link.get("uri", link.get("file")) == "painel.pdf"]
        assert len(panel_links) == 1, page.get_links()
        assert "/S /URI" in doc.xref_object(panel_links[0]["xref"])
        link_rect = panel_links[0]["from"]
        pdf_width = page.rect.width
        text = page.get_text()
        for expected in ("6,19", "6,99", "0,5319", "0,5245", "0,0074", "0,0045", "0,5122", "0,6806", "MSE", "ReLU", "Diagnóstico:"):
            assert expected in text, expected
        for removed in ("usando seus metadados", "Saída linear", "Um filme por ID", "Preparação aprendida", "Sinal observado", "SGD sem momento", "0,5342"):
            assert removed not in text, removed
        for block in page.get_text("blocks"):
            assert block[0] >= 0 and block[1] >= 0 and block[2] <= page.rect.width and block[3] <= page.rect.height, block
        page.get_pixmap().save(out / "slide_pdf.png")
    with zipfile.ZipFile(D3 / "05_entrega/desafio3.zip") as archive:
        assert archive.read("desafio3/slide.pdf") == pdf.read_bytes()
    assert (pdf.parent / "painel.pdf").read_bytes() == (D3 / "04_resultados/painel.pdf").read_bytes()
    # Testa a ação no próprio leitor PDF do Edge, além de conferir a anotação.
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", headless=True)
        page = browser.new_page(viewport={"width": 1400, "height": 950})
        page.goto(pdf.as_uri(), wait_until="load")
        page.wait_for_timeout(1000)
        scale = (1400 - 8) / pdf_width
        page.mouse.click(4 + (link_rect.x0 + link_rect.x1) / 2 * scale,
                         48 + (link_rect.y0 + link_rect.y1) / 2 * scale)
        page.wait_for_url("**/painel.pdf", timeout=10000)
        assert page.url == (pdf.parent / "painel.pdf").as_uri()
        page.wait_for_load_state("load")
        page.wait_for_timeout(1000)
        page.screenshot(path=str(out / "painel_aberto_pelo_link.png"))
        browser.close()
    report = {"status": "passed", "pdf_pages": 1, "single_code_block": True,
              "print_fits_1600_900": True, "pdf_panel_link": "painel.pdf", "pdf_panel_clicked_in_edge": True, "speakers": speakers, "links_checked": checked,
              "layouts": layouts, "offline_without_javascript": True, "zip_slide_identical": True,
              "review_images": str(out), "training_executed": False}
    (D3 / "_apoio/validacoes/apresentacao.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    verify()
