"""Confere todas as referências do ZIP e reproduz um treino de 43 e um de 44 entradas."""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

D3 = Path(__file__).resolve().parent.parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify():
    out = Path(tempfile.mkdtemp(prefix="d3-pacote-completo-"))
    dimensions = {}
    with zipfile.ZipFile(D3 / "05_entrega/desafio3.zip") as archive:
        assert archive.testzip() is None
        names = set(archive.namelist())
        for name in names:
            assert (out / name).resolve().is_relative_to(out), name
        required = {"treino.py", "experimentos.csv", "slide.pdf", "painel.pdf", "reproduzir.py", "requirements.txt", "README.md"}
        assert {"desafio3/" + key for key in required}.issubset(names)
        rows = list(csv.DictReader(io.StringIO(archive.read("desafio3/experimentos.csv").decode("utf-8"))))
        assert len(rows) == 67 and len({row["execucao"] for row in rows}) == 67
        for row in rows:
            config_path = "desafio3/" + row["config_path"]
            config = json.loads(archive.read(config_path))
            folder = str(Path(config_path).parent).replace("\\", "/")
            for file in ["curvas.csv", "resultado.json", "modelo.pt"]:
                assert folder + "/" + file in names, (row["execucao"], file)
            source = str(Path(folder).parent).replace("\\", "/") + "/codigo/treino_" + config["source_sha256"] + ".py"
            assert digest(archive.read(source)) == config["source_sha256"]
            data_path = "desafio3/" + row["dados_path"]
            prepared = json.loads(archive.read(data_path + "/preprocessamento.json"))
            raw = archive.read(data_path + "/dataset.npz")
            assert digest(raw) == prepared["dataset_npz_sha256"] == config["dataset_npz_sha256"]
            count = len(prepared["feature_names"])
            assert count == int(row["n_entradas"])
            with np.load(io.BytesIO(raw)) as tensors:
                assert tensors["x_train"].shape == (35470, count)
                assert tensors["x_val"].shape == (1272, count)
            dimensions[count] = dimensions.get(count, 0) + 1
        assert dimensions == {43: 6, 44: 61}, dimensions
        archive.extractall(out)
    root = out / "desafio3"
    receipts = []
    for key in ["controle__baseline_s17", "final__confirm_muon_warmup_cosine_s17"]:
        target = out / ("replica_43" if key.startswith("controle") else "replica_44")
        result = subprocess.run([sys.executable, "-X", "utf8", "reproduzir.py", "--execucao", key,
                                 "--out", str(target)], cwd=root, capture_output=True, text=True, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        report = json.loads((target / "verificacao.json").read_text(encoding="utf-8"))
        for check in ["curvas_identicas_byte_a_byte", "metricas_identicas", "inicializacao_identica", "lotes_identicos"]:
            assert report[check], (key, report)
        assert not report["teste_reavaliado"]
        receipts.append({"execucao": key, **report})
    result = {"status": "passed", "logs_completos": 67, "execucoes_por_entradas": dimensions,
              "snapshots_e_dados_conferidos_por_hash": True, "reproducoes": receipts,
              "teste_reavaliado": False, "pasta_temporaria": str(out)}
    (D3 / "_apoio/validacoes/pacote_completo.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "passed", "logs": 67, "entradas": dimensions,
                      "reproducoes_identicas": [r["execucao"] for r in receipts], "pasta": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    verify()
