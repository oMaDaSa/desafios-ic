"""Testa a combinação simples dos três checkpoints do D3."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch

from comparar_d3 import ORIGINAL, OUTPUT, SEEDS, read_json, sha, write_json
from treino import MLP

PLAN = Path(__file__).with_name("plano_media_d3.json")


def prediction(folder, seed, x):
    saved = torch.load(folder / f"s{seed}.pt", weights_only=True)
    model = MLP(saved["n_features"])
    model.load_state_dict(saved["model"])
    with torch.no_grad():
        return model(x) + saved["target_mean"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, default=OUTPUT / "media_checkpoints")
    parser.add_argument("--checkpoints", type=Path, default=OUTPUT / "media_checkpoints" / "pesos")
    parser.add_argument("--copiar-d3", action="store_true")
    args = parser.parse_args()
    if args.copiar_d3:
        args.checkpoints.mkdir(parents=True)
        for seed in SEEDS:
            path = ORIGINAL / "protocolo_final" / "logs" / f"confirm_muon_warmup_cosine_s{seed}" / "modelo.pt"
            shutil.copyfile(path, args.checkpoints / f"s{seed}.pt")
    torch.set_num_threads(1)
    args.saida.mkdir(parents=True, exist_ok=True)
    prepared = OUTPUT / "dados"
    with np.load(prepared / "desenvolvimento.npz", allow_pickle=False) as data:
        x, y = (torch.from_numpy(data[name]) for name in ("x3_val", "y_val"))
    preds = torch.stack([prediction(args.checkpoints, seed, x) for seed in SEEDS])
    individual = (preds-y).abs().mean(dim=1)
    expected = torch.tensor(read_json(prepared / "preparo.json")["referencia_d3"])
    torch.testing.assert_close(individual, expected, rtol=0, atol=1e-6)
    metric = (preds.mean(dim=0)-y).abs().mean().item()
    gain = individual[0].item() - metric
    write_json(args.saida / "validacao.json", {
        "plano": read_json(PLAN), "mae_por_semente": dict(zip(map(str, SEEDS), individual.tolist())),
        "mae_medio_individual": individual.mean().item(), "mae_media_previsoes": metric,
        "ganho_vs_s17": gain, "escolhida": gain >= .005,
        "hashes_checkpoints": {str(seed): sha(args.checkpoints / f"s{seed}.pt") for seed in SEEDS},
        "hash_dados": sha(prepared / "desenvolvimento.npz"), "hash_codigo": sha(Path(__file__)),
    })
    if gain >= .005:
        test = pd.read_csv(prepared / "testes_d3.csv")
        xtest = torch.from_numpy(np.load(prepared / "teste_d3.npy", allow_pickle=False))
        test["media_tres"] = torch.stack([prediction(args.checkpoints, seed, xtest) for seed in SEEDS]).mean(dim=0).numpy()
        parts = {"combinado": test, **{name: frame for name, frame in test.groupby("janela")}}
        write_json(args.saida / "teste_retrospectivo.json", {
            name: {"filmes": len(frame),
                   **{col: float((frame[col]-frame["vote_average"]).abs().mean())
                      for col in ("prediction_new", "media_tres")}}
            for name, frame in parts.items()
        })


if __name__ == "__main__":
    main()
