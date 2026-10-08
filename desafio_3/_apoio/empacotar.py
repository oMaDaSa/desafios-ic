"""Índice atual e ZIP do enunciado. Inclui somente D3, sem aulas ou pacotes antigos."""
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

D3 = Path(__file__).resolve().parent.parent
RESULTS = D3 / "04_resultados"
ORIGINAL_CODE = D3 / "_apoio/historico/codigo_original"

def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def campaign_rows():
    groups = [("inicial", RESULTS / "rodada_inicial")]
    treated = RESULTS / "rodada_tratada"
    groups += [("variante_" + p.name, p) for p in sorted((treated / "variantes").iterdir()) if p.is_dir()]
    groups += [("final", treated / "protocolo_final")]
    found = []
    for group, folder in groups:
        for row in read_rows(folder / "experimentos.csv"):
            found.append((group, folder, row))
    assert len(found) == 126
    return found

def index_rows(packaged=False):
    result = []
    for group, folder, old in campaign_rows():
        row = dict(old)
        key = group + "__" + row["run_id"]
        row["execucao"] = key
        row["campaign"] = group
        row["folder"] = folder.relative_to(D3).as_posix() if not packaged else "logs/" + group
        row["config_path"] = (folder.relative_to(D3).as_posix() + "/logs/" + row["run_id"] + "/config.json"
                              if not packaged else "logs/" + group + "/" + row["run_id"] + "/config.json")
        row["dados_path"] = folder.relative_to(D3).as_posix() + "/dados" if not packaged else "dados/" + group
        row["command"] = "python " + ("03_codigo/" if not packaged else "") + "reproduzir.py --execucao " + key
        result.append(row)
    assert len({r["execucao"] for r in result}) == 126
    return result

def csv_bytes(rows):
    fields = ["execucao", "campaign", "config_path", "dados_path"]
    fields += [k for k in rows[0] if k not in fields]
    fields += sorted({k for r in rows for k in r} - set(fields))
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")

def write_index():
    (RESULTS / "experimentos.csv").write_bytes(csv_bytes(index_rows()))
    print("Índice atualizado: 126 execuções, comandos relativos à raiz do desafio_3.")

def package():
    write_index()
    entries = {}
    def add(path, name):
        assert path.is_file(), path
        assert name not in entries
        entries[name] = path.read_bytes()
    # O arquivo do enunciado conserva a versão exata usada nas 126 execuções.
    add(ORIGINAL_CODE / "treino.py", "treino.py")
    add(D3 / "03_codigo/reproduzir.py", "reproduzir.py")
    add(D3 / "03_codigo/requirements.txt", "requirements.txt")
    add(D3 / "02_apresentacao/slide.pdf", "slide.pdf")
    add(RESULTS / "painel.pdf", "painel.pdf")
    entries["experimentos.csv"] = csv_bytes(index_rows(packaged=True))
    for group, folder, row in campaign_rows():
        run = folder / "logs" / row["run_id"]
        for path in sorted(run.iterdir()):
            if path.is_file(): add(path, "logs/" + group + "/" + row["run_id"] + "/" + path.name)
        snapshot = "treino_" + row["source_sha256"] + ".py"
        name = "logs/" + group + "/codigo/" + snapshot
        if name not in entries: add(folder / "logs/codigo" / snapshot, name)
        for filename in ["dataset.npz", "preprocessamento.json", "auditoria.json", "particoes.csv"]:
            name = "dados/" + group + "/" + filename
            if name not in entries: add(folder / "dados" / filename, name)
    # Evidência das duas avaliações finais, sem executar nova inferência.
    for stage, folder in [("inicial", RESULTS / "rodada_inicial"), ("tratada", RESULTS / "rodada_tratada")]:
        names = (["receita_congelada.json", "teste_final.json", "predicoes_teste.csv"] if stage == "inicial" else
                 ["teste_2026.json", "plano_teste_2026.json", "predicoes_2026.csv", "selecao_atributos.json", "resumo_melhoria.json"])
        for filename in names: add(folder / filename, "avaliacoes/" + stage + "/" + filename)
    add(RESULTS / "rodada_tratada/protocolo_final/receita_congelada.json", "avaliacoes/tratada/receita_congelada.json")
    entries["README.md"] = """# Desafio 3 — Matheus Dantas e Vanessa Dias

Esta pasta é a entrega do enunciado: treino.py configurável, experimentos.csv com 126 execuções, logs completos, painel.pdf e slide.pdf. Os dados preparados e os checkpoints permitem reproduzir qualquer linha sem baixar CSVs ou aulas.

Extraia o ZIP e, dentro de desafio3, execute:

```powershell
python -m pip install -r requirements.txt
python reproduzir.py
```

Isso reproduz a receita final da semente 17, usando o snapshot exato do código e os tensores cujo hash consta no registro. Saída em reproducoes/<data>, sem alterar os 126 resultados. O arquivo verificacao.json informa se as curvas e métricas coincidiram. O teste não é reavaliado.

Para outra execução, copie a coluna command de experimentos.csv. A coluna execucao distingue IDs repetidos entre campanhas. config_path e dados_path apontam os arquivos desta entrega. O treino configurável também aceita --optimizer, --lr, --schedule, --seed e --out (consulte python treino.py --help); --out precisa conter dados preparados numa subpasta dados.

logs e dados estão agrupados em inicial, variantes e final. As configurações históricas guardam comandos e datas da organização original: para executar nesta estrutura, use o índice da raiz. treino.py e os snapshots são byte a byte o código original; os caminhos são resolvidos por reproduzir.py.

Validação: MAE médio 0,5620 → 0,5293. No teste reservado de 2026, o ganho não se confirmou: 0,7256 original e 0,7265 tratado, nos mesmos 395 filmes. Ver slide.pdf, painel.pdf e avaliacoes/.

O ZIP não contém aulas, relatórios antigos, ferramentas de revisão, outros ZIPs ou a pasta completa do workspace. Sua extração produz a pasta desafio3 exigida para o repositório do grupo. A publicação/commit continua sendo uma etapa separada.
""".encode("utf-8")
    target = D3 / "05_entrega/desafio3.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, data in sorted(entries.items()): z.writestr("desafio3/" + name, data)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(entries)
        for name, data in entries.items(): assert z.read("desafio3/" + name) == data
        assert not any("/aulas/" in n or n.endswith(".zip") or "/_apoio/" in n for n in z.namelist())
    receipt = {"arquivo": "05_entrega/desafio3.zip", "arquivos": len(entries), "execucoes": 126,
               "bytes": target.stat().st_size, "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
               "zip_crc": True, "conteudo_conferido_byte_a_byte": True,
               "sem_aulas_outros_zips_ou_apoio": True}
    (D3 / "_apoio/validacoes/pacote.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=True))

if __name__ == "__main__":
    package()

