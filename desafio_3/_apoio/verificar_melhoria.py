"""Valida preparação e registros; audita o teste pelas predições já salvas."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

import sys
SUPPORT = Path(__file__).resolve().parent
sys.path.insert(0, str(SUPPORT.parent / "03_codigo"))
from treino import ROOT, Config, sha, schedule_factor, write_json
from melhorar_dados import OUT, development_frame, fit_features, transform, read


def verify():
    frame=development_frame()  # também confere os hashes de todos os CSVs originais
    old_test=read(ROOT/"teste_final.json")
    assert sha(ROOT/"receita_congelada.json")==old_test["recipe_sha256"]
    test_ids=set(pd.read_csv(ROOT/"dados/particoes.csv").query("split=='test'").id)
    run_count=0
    for folder in [p.parent.parent for p in OUT.rglob("dados/dataset.npz")]:
        state=read(folder/"dados/preprocessamento.json")
        parts=pd.read_csv(folder/"dados/particoes.csv")
        assert parts.id.is_unique and not test_ids.intersection(parts.id)
        assert set(parts.split)=={"train","val"}
        assert sha(folder/"dados/dataset.npz")==state["dataset_npz_sha256"]
        tr=frame[frame.id.isin(parts[parts.split=="train"].id)].sort_values(["date","id"])
        va=frame[frame.id.isin(parts[parts.split=="val"].id)].sort_values(["date","id"])
        assert tr.date.max()<va.date.min()
        fitted=fit_features(tr,state["numeric_fields"],state["credit_fields"])
        for key in ["numeric","credits","year_mean","year_std","target_mean","languages_min100_train","genres"]:
            assert state[key]==fitted[key],(folder,key)
        with np.load(folder/"dados/dataset.npz") as data:
            assert set(data.files)=={"x_train","x_val","y_train","y_val","id_train","id_val"}
            for split,subset in [("train",tr),("val",va)]:
                x,names=transform(subset,state)
                np.testing.assert_array_equal(data[f"x_{split}"],x)
                np.testing.assert_array_equal(data[f"y_{split}"],subset.vote_average.to_numpy(dtype="float32"))
            # Alterar nota/popularidade/votos/receita não muda as entradas da validação.
            changed=va.copy()
            changed.loc[:,["vote_average","popularity","vote_count","revenue"]]=999999
            safe,_=transform(changed,state)
            np.testing.assert_array_equal(data["x_val"],safe)
        df=pd.read_csv(folder/"experimentos.csv")
        assert df.run_id.is_unique
        for row in df.itertuples():
            run_count+=1
            cfg=Config(**read(folder/"logs"/row.run_id/"config.json")["config"])
            curves=pd.read_csv(folder/"logs"/row.run_id/"curvas.csv")
            assert row.source_sha256==sha(folder/"logs/codigo"/f"treino_{row.source_sha256}.py")
            assert "--out " in row.command
            for c in curves.itertuples():
                if not hasattr(c,"rho_global") or pd.isna(c.rho_global):continue
                assert np.isclose(c.lr,cfg.lr*schedule_factor(c.step,cfg),rtol=1e-10)
                if cfg.optimizer=="muon":assert np.isclose(c.lr_aux/c.lr,cfg.aux_lr/cfg.lr)
                for scope in ["global","hidden1","hidden2","hidden3","head"]:
                    assert np.isclose(getattr(c,f"rho_{scope}"),getattr(c,f"update_{scope}")/max(getattr(c,f"theta_{scope}"),1e-12))
                assert np.isclose(c.grad_global**2,sum(getattr(c,f"grad_{s}")**2 for s in ["hidden1","hidden2","hidden3","head"]))
            if row.status=="complete":
                assert curves.iloc[-1].step==cfg.steps and np.isclose(curves.iloc[-1].val_mae,row.val_mae)
        for _,g in df.groupby(["seed","steps"]):
            assert g.initial_parameters_sha256.nunique()==1
            assert g.batch_order_sha256.nunique()==1
    final=OUT/"protocolo_final"
    df=pd.read_csv(final/"experimentos.csv")
    assert len(df[df.phase=="baseline"])==3
    lr=df[df.phase=="lr"]
    assert set(lr.optimizer)=={"adam","adamw","sgd","nesterov","muon"}
    for opt,g in lr.groupby("optimizer"):
        assert len(g)>=5
        best=g.loc[g.val_mae.idxmin()].lr
        assert min(g.lr)<best<max(g.lr),(opt,best)
    for _,g in df[df.phase=="schedule"].groupby("optimizer"):
        assert set(g.schedule)=={"constant","cosine","warmup_cosine","step"}
    assert "muon" in set(df[df.phase=="schedule"].optimizer)
    assert len(df[df.phase=="confirm"])==9
    for _,g in df[df.phase=="confirm"].groupby(["optimizer","schedule"]):assert set(g.seed)=={17,29,43}
    assert not (final/"teste_final.json").exists()
    # Auditoria do adendo: usa predições salvas, sem nova inferência no teste.
    fresh=read(OUT/"teste_2026.json")
    plan=read(OUT/"plano_teste_2026.json")
    predictions=pd.read_csv(OUT/"predicoes_2026.csv")
    assert sha(OUT/"plano_teste_2026.json")==fresh["plan_sha256"]
    assert sha(final/"receita_congelada.json")==fresh["frozen_recipe_sha256"]==plan["new_recipe_sha256"]
    assert sha(ROOT/"receita_congelada.json")==plan["old_recipe_sha256"]
    assert sha(SUPPORT/"historico/codigo_original/avaliar_2026.py")==plan["source_sha256"]
    previous_ids=set(pd.read_csv(ROOT/"dados/particoes.csv").id)
    assert predictions.id.is_unique and not previous_ids.intersection(predictions.id)
    assert len(predictions)==fresh["n"]==395
    dates=pd.to_datetime(predictions.release_date)
    assert dates.between(plan["release_min"],plan["release_max"]).all()
    assert predictions.vote_count.ge(plan["minimum_votes"]).all()
    assert predictions.vote_average_target.between(*plan["target_range"]).all()
    for name,score in fresh["scores"].items():
        error=predictions[f"prediction_{name}"]-predictions.vote_average_target
        np.testing.assert_allclose(error.abs(),predictions[f"absolute_error_{name}"],atol=1e-6)
        assert np.isclose(error.abs().mean(),score["mae"],atol=1e-6)
        assert np.isclose(np.sqrt(np.square(error).mean()),score["rmse"],atol=1e-6)
    assert np.isclose(fresh["mae_improvement_same_films"],fresh["scores"]["original"]["mae"]-fresh["scores"]["tratada"]["mae"])
    summary={"status":"passed","new_runs_verified":run_count,"raw_csv_hashes_unchanged":True,
             "no_original_test_ids_in_new_tensors":True,"transform_fit_train_only":True,
             "features_invariant_to_target_votes_revenue_popularity":True,"norms_schedules_metrics_verified":True,
             "full_new_optimizer_protocol":True,"original_recipe_hash_matches_original_test_receipt":True,
             "new_test_2026_plan_recipe_hashes_verified":True,"new_test_2026_ids_disjoint_from_all_prior_splits":True,
             "new_test_2026_metrics_recomputed_from_saved_predictions":True,"new_test_inference_repeated":False}
    write_json(SUPPORT/"validacoes/pipeline_atual.json",summary)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":verify()
