"""Repete deterministicamente os oito SGD básicos para completar medidas por camada.

Preserva curvas.csv, config.json e resultado.json originais. Só grava os arquivos
camadas_replay.* depois de conferir, em cada ponto, os sinais globais originais.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from treino import Config, MLP, metrics, norm, sha, write_json

CODE = Path(__file__).resolve().parent
FINAL = (CODE.parent / "04_resultados/rodada_duracao_completa/protocolo_final"
         if CODE.name == "03_codigo" else CODE)
LAYERS = ("hidden1", "hidden2", "hidden3", "head")
COMMON = ("step", "train_batch_mse", "lr", "grad_global", "theta_global",
          "update_global", "rho_global", "clipped", "val_mse", "val_mae", "val_rmse")


def digest_parameters(model):
    return hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()


def load_dataset(folder):
    prep = json.loads((folder / "preprocessamento.json").read_text(encoding="utf-8"))
    audit = json.loads((folder / "auditoria.json").read_text(encoding="utf-8"))
    assert sha(folder / "dataset.npz") == prep["dataset_npz_sha256"]
    with np.load(folder / "dataset.npz") as data:
        tensors = {f"{key}_{split}": torch.from_numpy(data[f"{key}_{split}"].copy())
                   for split in ("train", "val") for key in ("x", "y")}
    return tensors, prep, audit


def replay(folder, dataset):
    meta = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    cfg = Config(**meta["config"])
    assert cfg.optimizer == "sgd_plain" and cfg.schedule == "constant"
    assert cfg.log_every == 20 and cfg.steps in (800, 2400)
    tensors, prep, audit = dataset
    assert meta["data_sha256"] == audit["data_sha256"]
    assert meta["dataset_npz_sha256"] == prep["dataset_npz_sha256"]
    assert meta["core_sha256"] == sha(CODE / "treino.py")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    model = MLP(tensors["x_train"].shape[1])
    assert digest_parameters(model) == meta["initial_parameters_sha256"]
    named = list(model.named_parameters())
    params = list(model.parameters())
    groups = [
        {"params": [p for _, p in named if p.ndim == 2], "weight_decay": cfg.weight_decay},
        {"params": [p for _, p in named if p.ndim != 2], "weight_decay": 0.0},
    ]
    opt = torch.optim.SGD(groups, lr=cfg.lr, momentum=0.0, nesterov=False)
    layer_params = {f"hidden{i + 1}": list(layer.parameters()) for i, layer in enumerate(model.hidden)}
    layer_params["head"] = list(model.head.parameters())
    generator = torch.Generator().manual_seed(cfg.seed + 10000)
    order = torch.cat([torch.randperm(len(tensors["x_train"]), generator=generator)
                       for _ in range(math.ceil(cfg.steps * cfg.batch_size / len(tensors["x_train"])))])[:cfg.steps * cfg.batch_size]
    assert hashlib.sha256(order.numpy().tobytes()).hexdigest() == meta["batch_order_sha256"]
    x, y = tensors["x_train"], tensors["y_train"]
    xv, yv = tensors["x_val"], tensors["y_val"]
    records = []
    for step in range(1, cfg.steps + 1):
        opt.zero_grad(set_to_none=True)
        idx = order[(step - 1) * cfg.batch_size:step * cfg.batch_size]
        loss = (model(x[idx]) - (y[idx] - prep["target_mean"])).square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        logging = step == 1 or step % cfg.log_every == 0 or step == cfg.steps
        if logging:
            before = {id(p): p.detach().clone() for p in params}
            rec = {"step": step, "train_batch_mse": loss.item(), "lr": cfg.lr,
                   "grad_global": norm([p.grad for p in params if p.grad is not None]),
                   "theta_global": norm(params)}
            for name, group in layer_params.items():
                rec[f"grad_{name}"] = norm([p.grad for p in group if p.grad is not None])
                rec[f"theta_{name}"] = norm(group)
        if cfg.clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(params, cfg.clip_norm)
        opt.step()
        assert all(torch.isfinite(p).all() for p in params)
        if logging:
            rec["update_global"] = norm([p.detach() - before[id(p)] for p in params])
            rec["rho_global"] = rec["update_global"] / max(rec["theta_global"], 1e-12)
            rec["clipped"] = cfg.clip_norm > 0 and rec["grad_global"] > cfg.clip_norm
            for name, group in layer_params.items():
                rec[f"update_{name}"] = norm([p.detach() - before[id(p)] for p in group])
                rec[f"rho_{name}"] = rec[f"update_{name}"] / max(rec[f"theta_{name}"], 1e-12)
            for name, value in metrics(model, xv, yv, prep["target_mean"]).items():
                rec[f"val_{name}"] = value
            records.append(rec)
    original = pd.read_csv(folder / "curvas.csv")
    reproduced = pd.DataFrame(records)
    assert len(original) == len(reproduced) == cfg.steps // cfg.log_every + 1
    for column in COMMON:
        assert column in original and column in reproduced
        if column == "clipped":
            assert original[column].tolist() == reproduced[column].tolist(), (folder.name, column)
        else:
            assert np.allclose(original[column], reproduced[column], rtol=1e-12, atol=1e-12), (folder.name, column)
    original_result = json.loads((folder / "resultado.json").read_text(encoding="utf-8"))
    assert math.isclose(records[-1]["val_mae"], original_result["val_mae"], rel_tol=1e-12)
    columns = ["step"] + [f"{kind}_{layer}" for layer in LAYERS
                            for kind in ("grad", "theta", "update", "rho")]
    proof = {
        "method": "repeticao deterministica, com os mesmos pesos iniciais, dados, lotes e otimizador",
        "original_run_id": folder.name,
        "original_source_sha256": meta["source_sha256"],
        "replay_source_sha256": sha(__file__),
        "core_sha256": meta["core_sha256"],
        "data_sha256": meta["data_sha256"],
        "initial_parameters_sha256": meta["initial_parameters_sha256"],
        "batch_order_sha256": meta["batch_order_sha256"],
        "interval_steps": cfg.log_every,
        "records": len(records),
        "checked_original_columns": list(COMMON),
        "shared_columns_equal_with_tolerance_1e-12": True,
        "supplemental_file": "camadas_replay.csv",
    }
    return reproduced[columns], proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FINAL, help="Pasta da rodada com dados/ e logs/")
    args = parser.parse_args()
    out = args.out.resolve()
    if (out / "dados/dataset.npz").is_file():
        data_folder, logs_folder = out / "dados", out / "logs"
    else:
        data_folder, logs_folder = out / "dados/final", out / "logs/final"
    dataset = load_dataset(data_folder)
    folders = [folder for folder in logs_folder.glob("sgd_plain_*") if (folder / "config.json").is_file()]
    assert folders, out
    if out == FINAL.resolve():
        assert len(folders) == 8, [folder.name for folder in folders]
    results = [(folder, *replay(folder, dataset)) for folder in sorted(folders)]
    for folder, layer_curve, proof in results:
        layer_curve.to_csv(folder / "camadas_replay.csv", index=False)
        write_json(folder / "camadas_replay.json", proof)
        print(f"{folder.name}: {len(layer_curve)} pontos conferidos e medidas por camada salvas")


if __name__ == "__main__":
    main()
