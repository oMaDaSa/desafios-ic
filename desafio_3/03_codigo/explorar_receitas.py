"""Quatro hipóteses adicionais em validação, separadas do protocolo entregue.

Mesmo MLP, dados, lotes, 2.400 passos e sementes da base SGD. Não consulta teste.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np

from treino import Config, load_data, train, write_json

ROOT = Path(__file__).resolve().parent.parent
FINAL = ROOT / "04_resultados/rodada_duracao_completa/protocolo_final"
OUT = ROOT / "04_resultados/exploracao_taxas_20261012"
SEEDS = (17, 29, 43)
RECIPES = (
    ("adamw_const_0p01", "adamw", "constant", 0.01, 0.001),
    ("adamw_aquec_cos_0p0316", "adamw", "warmup_cosine", 0.03162277660168379, 0.001),
    ("muon_aquec_cos_0p01", "muon", "warmup_cosine", 0.01, 0.1),
    ("sgd_momento_const_0p0316", "sgd", "constant", 0.03162277660168379, 0.001),
)


def main():
    (OUT / "dados").mkdir(parents=True, exist_ok=True)
    for source in (FINAL / "dados").iterdir():
        if source.is_file():
            target = OUT / "dados" / source.name
            if not target.exists():
                shutil.copy2(source, target)
            assert source.read_bytes() == target.read_bytes()
    dataset = load_data(OUT)
    baseline = json.loads((FINAL / "sgd_plain_resumo.json").read_text(encoding="utf-8"))
    assert tuple(baseline["seeds"]) == SEEDS
    assert baseline["data_sha256"] == dataset[2]["data_sha256"]
    old = json.loads((ROOT / "04_resultados/rodada_duracao_completa/resumo.json").read_text(encoding="utf-8"))["recommended"]
    report = {"status": "exploratorio, validacao apenas; nao integra o protocolo original",
              "seeds": SEEDS, "steps": 2400, "batch_size": 128,
              "baseline_sgd": baseline["values"], "recommended_adamw": old["values"], "recipes": []}
    for tag, optimizer, schedule, lr, aux_lr in RECIPES:
        values = []
        run_ids = []
        for seed in SEEDS:
            run_id = f"{tag}_s{seed}"
            target = OUT / "logs" / run_id / "resultado.json"
            if target.exists():
                result = json.loads(target.read_text(encoding="utf-8"))
            else:
                cfg = replace(Config(), optimizer=optimizer, lr=lr, schedule=schedule,
                              seed=seed, steps=2400, aux_lr=aux_lr)
                result = train(cfg, run_id, "exploratory", "verificar se supera a base SGD com margem entre sementes",
                               out=OUT, dataset=dataset)
            assert result["status"] == "complete" and result["steps_completed"] == 2400
            assert result["data_sha256"] == baseline["data_sha256"]
            values.append(result["val_mae"])
            run_ids.append(run_id)
        difference = np.asarray(baseline["values"]) - np.asarray(values)
        report["recipes"].append({"name": tag, "optimizer": optimizer, "schedule": schedule,
                                  "lr": lr, "aux_lr": aux_lr, "run_ids": run_ids,
                                  "val_mae": values, "mean": float(np.mean(values)),
                                  "std": float(np.std(values, ddof=1)),
                                  "gain_over_sgd_by_seed": difference.tolist(),
                                  "paired_gain_mean": float(np.mean(difference)),
                                  "paired_gain_std": float(np.std(difference, ddof=1))})
        write_json(OUT / "resumo.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
