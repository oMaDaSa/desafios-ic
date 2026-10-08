"""Verificações de integridade e instrumentação; não escolhe hiperparâmetros."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "03_codigo"))
from treino import ROOT, Config, MLP, load_data, make_optimizers, schedule_factor


def verify():
    data, prep, audit, _ = load_data()
    parts = pd.read_csv(ROOT / "dados/particoes.csv")
    assert parts.id.is_unique and len(parts) == audit["eligible"]
    years = pd.to_datetime(parts.release_date).dt.year
    assert years[parts.split=="train"].max() < years[parts.split=="val"].min()
    assert years[parts.split=="val"].max() < years[parts.split=="test"].min()
    assert abs(prep["year_mean"]-years[parts.split=="train"].mean()) < 1e-9
    assert abs(prep["target_mean"]-data["y_train"].double().mean().item()) < 1e-6
    assert not any(n in prep["feature_names"] for n in ["vote_average","vote_count","revenue","popularity","id"])
    cfg = Config(optimizer="muon",schedule="warmup_cosine",steps=800,lr=.03,aux_lr=.001)
    assert schedule_factor(80,cfg)==1
    assert abs(schedule_factor(800,cfg)-.01) < 1e-12
    model = MLP(audit["n_features"])
    opts, _ = make_optimizers(model,cfg)
    owner = {id(p):type(o).__name__ for o in opts for g in o.param_groups for p in g["params"]}
    assert len(owner)==len(list(model.parameters()))
    for name,p in model.named_parameters():
        expected = "Muon" if name.startswith("hidden.") and p.ndim==2 else "AdamW"
        assert owner[id(p)]==expected
    checked = 0
    csv = pd.read_csv(ROOT / "experimentos.csv")
    assert csv.run_id.is_unique
    for row in csv.itertuples():
        folder = ROOT / "logs" / row.run_id
        meta = json.loads((folder/"config.json").read_text(encoding="utf-8"))
        cfg = Config(**meta["config"])
        curves = pd.read_csv(folder/"curvas.csv")
        normal = curves[curves.val_mae.notna()] if "val_mae" in curves else curves.iloc[:0]
        for c in normal.itertuples():
            assert np.isclose(c.lr,cfg.lr*schedule_factor(c.step,cfg),rtol=1e-10)
            for scope in ["global","hidden1","hidden2","hidden3","head"]:
                assert np.isclose(getattr(c,f"rho_{scope}"),getattr(c,f"update_{scope}")/max(getattr(c,f"theta_{scope}"),1e-12))
            assert np.isclose(c.grad_global**2,sum(getattr(c,f"grad_{n}")**2 for n in ["hidden1","hidden2","hidden3","head"]))
            if cfg.optimizer=="muon":
                assert np.isclose(c.lr_aux/c.lr,cfg.aux_lr/cfg.lr,rtol=1e-9)
        if row.status=="complete":
            assert len(normal)==cfg.steps//cfg.log_every+1+(cfg.steps%cfg.log_every!=0)
            assert normal.iloc[-1].step==cfg.steps
            assert np.isclose(row.val_mae,normal.iloc[-1].val_mae,rtol=1e-10)
        checked += 1
    # Dentro do mesmo orçamento/semente, inicialização e ordem de lotes são idênticas.
    for _,g in csv.groupby(["seed","steps","batch_size"]):
        assert g.initial_parameters_sha256.nunique()==1
        assert g.batch_order_sha256.nunique()==1
    print(f"OK: partições sem vazamento por ID/data; agenda; Muon; normas; {checked} execuções e controles pareados.")


if __name__=="__main__":
    verify()
