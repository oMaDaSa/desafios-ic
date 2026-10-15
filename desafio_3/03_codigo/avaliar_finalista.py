"""Registra a revisão da escolha entre os três finalistas do D3.

Preserva o congelamento e a avaliação originais. As avaliações temporais aqui
são retrospectivas: esses períodos já tinham sido consultados anteriormente.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import pandas as pd

import duracao_completa as campaign
from treino import write_json

ROUND = Path(__file__).resolve().parent.parent / "04_resultados/rodada_duracao_completa"
FINAL = ROUND / "protocolo_final"
DEST = ROUND / "finalista_muon"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    frozen = read(FINAL / "receita_congelada.json")
    winner = frozen["lowest_mean"]
    assert winner["optimizer"] == "muon" and winner["schedule"] == "warmup_cosine"
    assert any(item["run_ids"] == winner["run_ids"] for item in frozen["confirmation"])
    run_id = winner["run_ids"][0]
    config = read(FINAL / "logs" / run_id / "config.json")["config"]
    runs = pd.read_csv(FINAL / "experimentos.csv")
    rows = runs.loc[runs.phase.eq("baseline")].sort_values("seed")
    basic = {"optimizer": "adam", "schedule": "constant", "lr": .001,
             "values": rows.val_mae.tolist(), "mean": float(rows.val_mae.mean()),
             "std": float(rows.val_mae.std(ddof=1)), "run_ids": rows.run_id.tolist()}
    diff = np.asarray(basic["values"]) - np.asarray(winner["values"])

    # As funções antigas gravam em campaign.OUT. Apontamos apenas os arquivos
    # novos para outra pasta; dados, checkpoint e resultados antigos ficam intactos.
    DEST.mkdir(parents=True, exist_ok=True)
    campaign.OUT = DEST
    torch.set_num_threads(1)
    test_2026 = campaign.retrospective_2026(FINAL, run_id)
    test_2023_2025 = campaign.retrospective_2023_2025(FINAL, run_id)
    report = {
        "status": "revisao_posterior_da_escolha; testes temporais retrospectivos",
        "criterion": "menor MAE medio entre as tres combinacoes confirmadas",
        "original_frozen_choice": frozen["selected"],
        "chosen_finalist": {**winner, "lr": config["lr"], "aux_lr": config["aux_lr"]},
        "baseline": basic,
        "paired_gain_over_baseline": diff.tolist(),
        "paired_gain_mean": float(diff.mean()),
        "paired_gain_std": float(diff.std(ddof=1)),
        "positive_seed_count": int((diff > 0).sum()),
        "test_2023_2025": test_2023_2025,
        "test_2026": test_2026,
        "test_run_id": run_id,
    }
    write_json(DEST / "resumo.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
