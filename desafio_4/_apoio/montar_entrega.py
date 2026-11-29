"""Gera o relatório curto e publica o material da dupla e o ZIP do professor."""
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile
import json

import pymupdf
from playwright.sync_api import sync_playwright

from gerar_painel import FINAL, RESULTS, ROOT, generate, number, read

DELIVERY = ROOT / "05_entrega"
PRESENTATION = ROOT / "02_apresentacao"
REPORT = ROOT / "01_estudo" / "relatorio_entrega.pdf"
PANEL = RESULTS / "painel.pdf"
TEMPLATE = Path(__file__).with_name("recursos") / "relatorio_professor.html"

PROFESSOR_README = """# Previsão de notas no TMDB · GBC073

Matheus Dantas e Vanessa Dias

- [Relatório curto](relatorio.pdf)
- [Painel técnico](painel.pdf)

O resultado principal é o MAE de **0,5845**, no teste aleatório de 5.838 filmes
com pelo menos dez votos na coleta. Os arquivos em `dados/aleatorio/`
guardam as partições e o preparo usados neste resultado. O diretório
`resultados/` guarda as métricas, as três curvas exibidas no painel e o checkpoint
da rede escolhida. `resultados/votos_e_creditos/` reúne as comparações de validação
e os tempos dos cortes de votos e das variantes com nomes de direção e elenco.

## Reproduzir

Abra um terminal na raiz do ZIP extraído. A execução original usou
Python 3.14.7 e PyTorch 2.14.0+cpu.

```powershell
python -m pip install -r 03_codigo/requirements.txt
python 03_codigo/final_10_votos.py --dados dados --somente-aleatorio --saida reproducao
```

Esse treino reproduz a seleção e o teste da MLP de 98 entradas. O [plano do
recorte final](03_codigo/plano_final_10_votos.json) descreve o corte e a escolha.

## Figura de ativações do painel

```powershell
python 03_codigo/comparar_ativacoes.py --dados dados/aleatorio --referencia reproducao/selecao.json --saida reproducao_ativacoes
```

Esse comando usa os resultados ReLU do primeiro treino como referência.
"""


def generate_report():
    cuts = read(RESULTS / "refino_mlp" / "selecao.json")["aleatorio"]
    new_runs = read(RESULTS / "votos_e_creditos" / "validacao.json")
    broad = read(RESULTS / "rodada_mae" / "teste_retrospectivo.json")["aleatorio"]["comparacao"]["base"]
    test = read(FINAL / "teste.json")["aleatorio"]
    values = {
        "min4": cuts["min4"]["media"], "min6": cuts["min6"]["media"], "min10": cuts["referencia"]["media"],
        **{f"min{cutoff}": new_runs[cutoff]["validacao"]["10"]["mae"] for cutoff in ("20", "50", "100")},
        "creditos": new_runs["direcao_e_elenco"]["validacao"]["10"]["mae"],
        "amplo": broad["10_mais"]["mae"], "mae": test["mae"], "mediana": test["mae_mediana"],
    }
    html = TEMPLATE.read_text(encoding="utf-8")
    for name, value in values.items():
        html = html.replace("{{" + name + "}}", number(value))
    assert "{{" not in html
    with sync_playwright() as playwright:
        edge = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
        browser = playwright.chromium.launch(executable_path=edge, headless=True)
        page = browser.new_page()
        page.set_content(html)
        page.pdf(path=str(REPORT), print_background=True, prefer_css_page_size=True)
        browser.close()


def render_evidence(preview):
    generate()
    generate_report()
    for source, count, expected in (
        (REPORT, 1, ("0,5845", "0,7283", "0,5684", "0,5756", "0,5708", "0,5788", "0,6386", "0,7126", "0,5670", "0,6226")),
        (PANEL, 4, ("0,5845", "0,7283", "0,5684", "0,5703", "0,5695", "0,337")),
    ):
        with pymupdf.open(source) as pdf:
            assert len(pdf) == count
            contents = "\n".join(page.get_text() for page in pdf)
            assert all(value in contents for value in expected), source
            for i, page in enumerate(pdf, 1):
                for x0, y0, x1, y1, *_ in page.get_text("blocks"):
                    assert 0 <= x0 < x1 <= page.rect.width and 0 <= y0 < y1 <= page.rect.height, (source, i)
                page.get_pixmap(matrix=pymupdf.Matrix(1.1, 1.1), alpha=False).save(
                    preview / f"{'painel' if source == PANEL else 'relatorio'}-{i}.png"
                )


def publish_team():
    for name in ("slide.pdf", "apresentacao_trabalho_final.html"):
        copyfile(PRESENTATION / name, DELIVERY / name)
    copyfile(PANEL, DELIVERY / "painel.pdf")
    for name, old_link in (
        ("roteiro.html", "../01_estudo/guia_trabalho_final.html"),
        ("roteiro_painel.html", "../04_resultados/painel.pdf"),
    ):
        text = (PRESENTATION / name).read_text(encoding="utf-8")
        assert old_link in text
        text = text.replace(old_link, "painel.pdf")
        text = text.replace("O relatório tem os detalhes para perguntas.", "O painel tem os gráficos de apoio.")
        text = text.replace("Abrir relatório", "Abrir painel")
        (DELIVERY / name).write_text(text, encoding="utf-8")


def package():
    code = ROOT / "03_codigo"
    chosen = FINAL / "logs" / "aleatorio" / "muon_sem_pessoas"
    data = FINAL / "dados" / "aleatorio"
    files = {
        "relatorio.pdf": REPORT, "painel.pdf": PANEL,
        **{f"03_codigo/{name}": code / name for name in (
            "final_10_votos.py", "comparar_ativacoes.py", "experimentar.py", "preparar_dados.py",
            "treino.py", "plano.json", "plano_final_10_votos.json", "plano_ativacoes.json", "requirements.txt")},
        **{f"dados/aleatorio/{name}": data / name for name in (
            "particoes.csv", "preprocessamento.json", "train.npz", "val.npz", "test.npz")},
        "resultados/selecao.json": FINAL / "selecao.json",
        "resultados/ativacoes.json": RESULTS / "ativacoes" / "validacao.json",
        **{f"resultados/votos_e_creditos/{name}": RESULTS / "votos_e_creditos" / name
           for name in ("validacao.json", "experimentos.csv", "proveniencia.json")},
        "resultados/modelo.pt": chosen / "s17" / "modelo.pt",
        **{f"resultados/curvas/s{seed}.csv": chosen / f"s{seed}" / "curvas.csv" for seed in (17, 29, 43)},
    }
    config = read(chosen / "s17" / "resultado.json")
    config["curvas"] = "curvas/s17.csv"
    config["comando"] = (
        f"python 03_codigo/final_10_votos.py --dados dados --execucao {config['execucao']} --saida reproducao_s17"
    )
    text_files = {"README.md": PROFESSOR_README, **{
        name: json.dumps(value, ensure_ascii=False, indent=2) + "\n"
        for name, value in {
            "resultados/teste.json": {"aleatorio": read(FINAL / "teste.json")["aleatorio"]},
            "resultados/configuracao.json": config,
        }.items()
    }}
    path = DELIVERY / "trabalho_final_tmdb.zip"
    with TemporaryDirectory(dir=DELIVERY) as temp:
        staged = Path(temp) / path.name
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
            for name, source in files.items():
                archive.write(source, f"trabalho_final_tmdb/{name}")
            for name, source in text_files.items():
                archive.writestr(f"trabalho_final_tmdb/{name}", source)
        with ZipFile(staged) as archive:
            assert archive.testzip() is None
            assert set(archive.namelist()) == {
                f"trabalho_final_tmdb/{name}" for name in (*files, *text_files)
            }
            for name, source in files.items():
                assert archive.read(f"trabalho_final_tmdb/{name}") == source.read_bytes()
        staged.replace(path)
    return path
