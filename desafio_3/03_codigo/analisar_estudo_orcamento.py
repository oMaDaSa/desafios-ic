"""Analisa somente os checkpoints de validacao do estudo de orcamento.

Execute na raiz do D3: python 03_codigo/analisar_estudo_orcamento.py
Nao treina, nao consulta os testes reservados e nao altera apresentacoes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from treino import MLP, load_data, write_json

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "04_resultados" / "estudo_orcamento_2000"
SEEDS = (17, 29, 43)


def predictions(case):
    folder = OUT / "variantes" / case
    tensors, prep, _, ids = load_data(folder)
    parts = pd.read_csv(folder / "dados" / "particoes.csv")
    part = parts.loc[parts.split.eq("val")].reset_index(drop=True)
    assert np.array_equal(part.id.to_numpy(dtype=np.int64), ids["val"])
    output = []
    for seed in SEEDS:
        run = folder / "logs" / f"{case}_s{seed}"
        checkpoint = torch.load(run / "modelo.pt", weights_only=True)
        model = MLP(checkpoint["n_features"])
        model.load_state_dict(checkpoint["model"])
        model.eval()
        with torch.no_grad():
            pred = (model(tensors["x_val"]) + prep["target_mean"]).numpy()
        result = json.loads((run / "resultado.json").read_text(encoding="utf-8"))
        errors = np.abs(pred - tensors["y_val"].numpy())
        assert abs(float(errors.mean()) - result["val_mae"]) < 1e-6
        output.append(pd.DataFrame({"case": case, "seed": seed, "id": ids["val"],
                                    "year": pd.to_datetime(part.release_date).dt.year,
                                    "budget": part.budget, "actual": tensors["y_val"].numpy(),
                                    "prediction": pred, "absolute_error": errors}))
    return pd.concat(output, ignore_index=True)


def compare(a, b):
    left = predictions(a)
    right = predictions(b)
    paired = left.merge(right[["seed", "id", "absolute_error"]], on=["seed", "id"],
                        suffixes=("_before", "_after"), validate="one_to_one")
    assert len(paired) == len(left) == len(right)
    paired["gain"] = paired.absolute_error_before - paired.absolute_error_after
    groups = {"all": paired}
    groups.update({str(year): part for year, part in paired.groupby("year")})
    paired["budget_group"] = pd.qcut(paired.budget, 4, labels=False, duplicates="drop")
    groups.update({f"budget_q{int(q)+1}": part for q, part in paired.groupby("budget_group")})
    return paired, {name: {"films": int(len(part)//len(SEEDS)),
                           "mae_before": float(part.absolute_error_before.mean()),
                           "mae_after": float(part.absolute_error_after.mean()),
                           "gain": float(part.gain.mean())}
                    for name, part in groups.items()}


def main():
    result = json.loads((OUT / "resumo.json").read_text(encoding="utf-8"))
    base, budget = compare("base_idiomas100", "orcamento_2000")
    studio_pairs, studio_summary = compare("estudio_controle", "estudio_incluido")
    full = pd.concat([base.assign(comparison="budget_vs_base"),
                      studio_pairs.assign(comparison="studio_vs_base")], ignore_index=True)
    full.to_csv(OUT / "predicoes_validacao_pareadas.csv", index=False)
    report = {"budget_vs_base": budget, "studio_vs_base": studio_summary,
              "test_evaluated": False, "n_rows": len(full)}
    write_json(OUT / "diagnostico_validacao.json", report)
    print(json.dumps({"budget": budget, "studio": studio_summary}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
