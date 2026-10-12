"""Índice e ZIP atuais: somente a rodada com duração válida, preservando histórico fora dele."""
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

D3 = Path(__file__).resolve().parent.parent
RESULTS = D3 / "04_resultados"
ROUND = RESULTS / "rodada_duracao_completa"
GROUPS = [("controle", ROUND / "controle_43"), ("final", ROUND / "protocolo_final")]


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def campaign_rows():
    found = [(name, folder, row) for name, folder in GROUPS
             for row in rows(folder / "experimentos.csv")]
    assert len(found) >= 50
    return found


def index_rows(packaged=False):
    result = []
    for group, folder, old in campaign_rows():
        row = dict(old)
        key = f"{group}__{row['run_id']}"
        prefix = f"logs/{group}" if packaged else folder.relative_to(D3).as_posix() + "/logs"
        data = f"dados/{group}" if packaged else folder.relative_to(D3).as_posix() + "/dados"
        row.update({"execucao": key, "campaign": group,
                    "config_path": prefix + "/" + row["run_id"] + "/config.json",
                    "dados_path": data,
                    "command": "python " + ("" if packaged else "03_codigo/")
                               + "reproduzir.py --execucao " + key})
        result.append(row)
    assert len({r["execucao"] for r in result}) == len(result)
    return result


def csv_bytes(data):
    fields = ["execucao", "campaign", "config_path", "dados_path"]
    fields += [key for key in data[0] if key not in fields]
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader(); writer.writerows(data)
    return out.getvalue().encode("utf-8")


def package():
    found = campaign_rows()
    (RESULTS / "experimentos.csv").write_bytes(csv_bytes(index_rows()))
    entries = {}

    def add(path, name):
        path = Path(path)
        assert path.is_file(), path
        assert name not in entries, name
        entries[name] = path.read_bytes()

    for name in ("treino.py", "sgd_referencia.py", "completar_sgd_camadas.py", "avaliar_finalista.py", "protocolo.py", "melhorar_dados.py", "duracao_completa.py",
                 "reproduzir.py", "requirements.txt"):
        add(D3 / "03_codigo" / name, name)
    add(D3 / "02_apresentacao/slide.pdf", "slide.pdf")
    add(RESULTS / "painel.pdf", "painel.pdf")
    entries["experimentos.csv"] = csv_bytes(index_rows(packaged=True))
    for group, folder, row in found:
        log = folder / "logs" / row["run_id"]
        for path in log.iterdir():
            if path.is_file():
                name = "logs/" + group + "/" + row["run_id"] + "/" + path.name
                if name not in entries: add(path, name)
        source = "treino_" + row["source_sha256"] + ".py"
        name = "logs/" + group + "/codigo/" + source
        if name not in entries: add(folder / "logs/codigo" / source, name)
    for group, folder in GROUPS:
        for name in ("dataset.npz", "preprocessamento.json", "auditoria.json", "particoes.csv"):
            add(folder / "dados" / name, f"dados/{group}/{name}")
    for name in ("resumo.json", "receita_recomendada.json", "predicoes_2026_retrospectivo.csv",
                 "predicoes_2023_2025_retrospectivo.csv"):
        add(ROUND / name, "avaliacao/controle_anterior/" + name)
    for name in ("resumo.json", "predicoes_2026_retrospectivo.csv",
                 "predicoes_2023_2025_retrospectivo.csv"):
        add(ROUND / "finalista_muon" / name, "avaliacao/finalista_muon/" + name)
    for name in ("receita_congelada.json", "plano.json", "selecao_taxas.json", "candidatos.json", "sgd_plain_resumo.json"):
        add(ROUND / "protocolo_final" / name, "avaliacao/" + name)
    entries["README.md"] = (f"""# Desafio 3 — Matheus Dantas e Vanessa Dias

Esta entrega usa apenas filmes com `runtime` positiva e finita. Não há substituição pela mediana: 57 filmes saíram do treino e 2 da validação. O MLP atual recebe 44 entradas, uma delas a duração transformada.

Os {len(found)} treinos deste ZIP incluem controles adicionais e o protocolo completo de otimizadores. O índice `experimentos.csv` aponta dados, configurações, logs, curvas e checkpoints. Para reproduzir a receita escolhida entre os três finalistas (Muon com aquecimento + cosseno, semente 17):

```powershell
python -m pip install -r requirements.txt
python reproduzir.py
```

Na validação de 1.272 filmes, a base com SGD sem momento teve MAE médio 0,5342 e o Muon escolhido entre os finalistas, 0,5245, em três sementes. Uma semente favoreceu SGD; não há vantagem consistente demonstrada. Nos 2.028 filmes elegíveis de 2023–2025, o MAE do checkpoint Muon da semente 17 foi 0,5122; nos 385 de 2026, 0,6806. Ambos os resultados são retrospectivos, pois os períodos já tinham sido consultados antes. A revisão da escolha está em `avaliacao/finalista_muon/`; os controles anteriores ficam em `avaliacao/controle_anterior/`. `avaliacao/receita_congelada.json` preserva a escolha automática original, diferente da revisão explicada no resumo do Muon.

A base de comparação do MLP é SGD sem momento, com oito execuções: cinco taxas em treino curto e três sementes na taxa escolhida, todos com esquema constante. Os resultados estão em `avaliacao/sgd_plain_resumo.json` e o código em `sgd_referencia.py`. Os registros globais originais foram preservados; `camadas_replay.csv` e `camadas_replay.json` em cada pasta SGD contêm medidas por camada geradas por repetição determinística e conferidas contra os sinais globais. `completar_sgd_camadas.py` reproduz essa conferência. O SGD da comparação obrigatória usa momento 0,9. `schedule` designa o esquema de variação da taxa de aprendizado; os quatro esquemas foram comparados para AdamW e Muon após a busca de taxas.

`slide.pdf` resume a apresentação. `painel.pdf` mostra perda, gradiente, pesos, taxa, comparação por camada e busca/confirmação. A reprodução usa o snapshot de `treino.py` e o tensor cujo hash consta na configuração. Os CSVs brutos não estão no ZIP; são preservados no workspace `ic/tmdb/`. O envio ao repositório do grupo é separado desta geração local.
""").encode("utf-8")
    target = D3 / "05_entrega/desafio3.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, value in sorted(entries.items()):
            archive.writestr("desafio3/" + name, value)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(entries)
        for name, value in entries.items():
            assert archive.read("desafio3/" + name) == value
    receipt = {"arquivo": "05_entrega/desafio3.zip", "arquivos": len(entries),
               "execucoes": len(found), "bytes": target.stat().st_size,
               "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
               "zip_crc": True, "conteudo_conferido_byte_a_byte": True}
    (D3 / "_apoio/validacoes/pacote.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    package()
