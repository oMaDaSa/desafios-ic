"""Reproduz o treino e o teste da MLP refinada com as partições prontas."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experimentar import load_partition, write_json
from treino import evaluate, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dados", required=True, type=Path)
    parser.add_argument("--saida", required=True, type=Path)
    parser.add_argument("--semente", type=int, choices=(17, 29, 43), default=17)
    args = parser.parse_args()
    if args.saida.exists():
        parser.error("Use uma pasta de saída nova")

    config = json.loads((args.dados / "configuracao.json").read_text(encoding="utf-8"))
    training, names = load_partition(args.dados / "train.npz")
    validation, validation_names = load_partition(args.dados / "val.npz")
    if validation_names != names:
        raise ValueError("Treino e validação com colunas diferentes")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.saida.mkdir(parents=True)
    model, result, curves = train(training, validation, "muon", args.semente, config["treino"],
                                  hidden=config["ocultas"], loss_name=config["perda"])
    pd.DataFrame(curves).to_csv(args.saida / "curvas.csv", index=False)
    write_json(args.saida / "validacao.json", result)
    if result["situacao"] != "complete":
        raise RuntimeError(result["situacao"])
    torch.save(model.state_dict(), args.saida / "modelo.pt")

    if args.semente == config["semente_teste"]:
        (x, y), test_names = load_partition(args.dados / "test.npz")
        if test_names != names:
            raise ValueError("Treino e teste com colunas diferentes")
        metrics = evaluate(model, x, y, result["media_treino"])
        median = float(np.median(training[1].numpy()))
        metrics.update({"filmes": len(y), "rmse": metrics["mse"] ** 0.5,
                        "mae_mediana": (y - median).abs().mean().item()})
        write_json(args.saida / "teste.json", metrics)
        print(f"MAE de teste: {metrics['mae']:.6f}")
    print(f"MAE de validação: {result['mae_validacao']:.6f}")


if __name__ == "__main__":
    main()
