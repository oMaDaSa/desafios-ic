"""Índice e ZIP atuais: somente a rodada com duração válida, preservando histórico fora dele."""
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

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
                    "n_entradas": len(json.loads((folder / "dados/preprocessamento.json").read_text(encoding="utf-8"))["feature_names"]),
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
    entries = {}

    def add(path, name):
        path = Path(path)
        assert path.is_file(), path
        assert name not in entries, name
        entries[name] = path.read_bytes()

    add(D3 / "03_codigo/treinar_modelo.py", "treino.py")
    add(D3 / "03_codigo/reproduzir.py", "reproduzir.py")
    entries["base_treino.csv"] = prepared_csv_bytes()
    records = index_rows(packaged=True)
    entries["experimentos.csv"] = csv_bytes(records)
    (RESULTS / "experimentos.csv").write_bytes(csv_bytes(index_rows()))
    entries["requirements.txt"] = b"numpy==2.5.3\npandas==3.0.6\ntorch==2.14.0\n"
    add(D3 / "04_resultados/painel.pdf", "painel.pdf")
    add(D3 / "02_apresentacao/slide.pdf", "slide.pdf")
    add(ROUND / "resumo_apresentacao.json", "resumo.json")
    add(D3 / "_apoio/recursos/README_entrega.md", "README.md")
    for group, folder in GROUPS:
        for name in ["dataset.npz", "preprocessamento.json", "auditoria.json", "particoes.csv"]:
            add(folder / "dados" / name, f"dados/{group}/{name}")
        for row in rows(folder / "experimentos.csv"):
            logdir = folder / "logs" / row["run_id"]
            for name in ["config.json", "curvas.csv", "resultado.json", "modelo.pt"]:
                add(logdir / name, f"logs/{group}/{row['run_id']}/{name}")
            for name in ["camadas_replay.csv", "camadas_replay.json"]:
                if (logdir / name).exists():
                    add(logdir / name, f"logs/{group}/{row['run_id']}/{name}")
        for source in sorted((folder / "logs/codigo").glob("treino_*.py")):
            add(source, f"logs/{group}/codigo/{source.name}")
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
               "execucoes_com_logs": len(records), "entradas": sorted({r["n_entradas"] for r in records}),
               "bytes": target.stat().st_size, "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
               "zip_crc": True, "conteudo_conferido_byte_a_byte": True}
    (D3 / "_apoio/validacoes/pacote.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False))


def prepared_csv_bytes():
    """Exporta exatamente as entradas do modelo e seus alvos para CSV legível."""
    folder = ROUND / "protocolo_final/dados"
    prep = json.loads((folder / "preprocessamento.json").read_text(encoding="utf-8"))
    columns = prep["feature_names"]
    npz = np.load(folder / "dataset.npz")

    partitions = {}
    with (folder / "particoes.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            partitions[int(row["id"])] = row

    genres = {
        "12": "aventura", "14": "fantasia", "16": "animacao", "18": "drama",
        "27": "terror", "28": "acao", "35": "comedia", "36": "historia",
        "37": "faroeste", "53": "suspense", "80": "crime", "99": "documentario",
        "878": "ficcao_cientifica", "9648": "misterio", "10402": "musica",
        "10749": "romance", "10751": "familia", "10752": "guerra", "10770": "filme_tv",
    }

    def header(name):
        if name == "year_z": return "ano_lancamento_z"
        if name == "month_sin": return "mes_seno"
        if name == "month_cos": return "mes_cosseno"
        if name.startswith("genre_"):
            suffix = name.removeprefix("genre_")
            return "genero_ausente" if suffix == "missing" else (
                "genero_desconhecido" if suffix == "unknown" else
                "genero_" + genres.get(suffix, suffix)
            )
        if name.startswith("lang_"):
            suffix = name.removeprefix("lang_")
            return "genero_ausente" if suffix == "missing" else (
                "genero_desconhecido" if suffix == "unknown" else
                "idioma_outro" if suffix == "other" else "idioma_" + suffix
            )
        if name == "runtime_log_z": return "duracao_log_z"
        return name

    # Lookup das durações brutas pelas referências de origem gravadas na partição.
    runtime_lookup = {}
    for source in sorted({row["source"] for row in partitions.values()}):
        used = {int(row["source_row"]): int(row["id"])
                for row in partitions.values() if row["source"] == source}
        path = D3.parent / "tmdb" / source
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for index, row in enumerate(csv.DictReader(stream)):
                if index in used:
                    value = float(row["runtime"])
                    if not np.isfinite(value) or value <= 0:
                        raise ValueError(f"Duração inválida no filme {used[index]}")
                    runtime_lookup[used[index]] = value
                if index >= max(used, default=-1):
                    break

    output = io.StringIO(newline="")
    names = ["id", "split", "vote_average", "duracao_minutos"] + [header(c) for c in columns]
    writer = csv.DictWriter(output, fieldnames=names)
    writer.writeheader()
    total = 0
    for split in ("train", "val"):
        ids = npz[f"id_{split}"]
        x, y = npz[f"x_{split}"], npz[f"y_{split}"]
        for i, identifier in enumerate(ids):
            identifier = int(identifier)
            if identifier not in runtime_lookup or partitions[identifier]["split"] != split:
                raise ValueError(f"Partição/duração ausente para {identifier}")
            row = {"id": identifier, "split": split, "vote_average": f"{float(y[i]):.9g}",
                   "duracao_minutos": f"{runtime_lookup[identifier]:.7g}"}
            row.update({header(name): f"{float(value):.9g}" for name, value in zip(columns, x[i])})
            writer.writerow(row)
            total += 1
    if total != 36742:
        raise ValueError(f"Quantidade inesperada de linhas na base preparada: {total}")
    return output.getvalue().encode("utf-8")


if __name__ == "__main__":
    package()
