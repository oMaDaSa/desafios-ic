"""Teste adicional predefinido, primeiro semestre de 2026, após congelar a extensão.

Não reabre 2023–2025. Compara somente checkpoints já escolhidos, semente 17.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

from treino import ROOT, DATA, MLP, sha, write_json
from melhorar_dados import OUT, read, transform


def evaluate():
    result_path=OUT/"teste_2026.json"
    if result_path.exists():raise FileExistsError("Teste 2026 já executado; ler o resultado salvo, sem reavaliar para selecionar.")
    final=OUT/"protocolo_final"
    frozen=read(final/"receita_congelada.json")
    original=read(ROOT/"receita_congelada.json")
    plan={"scope":"Adendo após a seleção: aproveitar 2026, excluído de todos os treinos/validações/testes anteriores",
          "created_before_loading_test_rows":True,"release_min":"2026-01-01","release_max":"2026-06-30",
          "cut_reason":"Primeiro semestre completo; reduz imaturidade frente a lançamentos do fim de 2026; sem seleção pelo erro",
          "minimum_votes":10,"target_range":[0,10],"seed_predefined":17,
          "new_checkpoint":frozen["test_run_id"],"old_checkpoint":original["test_run_id"],
          "new_recipe_sha256":sha(final/"receita_congelada.json"),"old_recipe_sha256":sha(ROOT/"receita_congelada.json"),
          "comparators":["receita nova congelada, semente 17","receita antiga congelada, semente 17","mediana do treino antigo"],
          "stop_rule":"Uma avaliação; não alterar receita nem cortes após observar resultados",
          "training_until":2020,"selection_years":[2021,2022],"old_test_2023_2025":"não reavaliado",
          "source_sha256":sha(__file__)}
    if (OUT/"plano_teste_2026.json").exists():assert read(OUT/"plano_teste_2026.json")==plan
    else:write_json(OUT/"plano_teste_2026.json",plan)
    audit=read(ROOT/"dados/auditoria.json")
    for f in audit["files"]:assert sha(DATA/f["file"])==f["sha256"]
    raw=pd.concat([pd.read_csv(DATA/f["file"]).assign(source=f["file"],source_row=lambda d:np.arange(len(d))) for f in audit["files"]],ignore_index=True)
    frame=raw.sort_values(["id","vote_count","source","source_row"],ascending=[True,False,True,True],kind="stable").drop_duplicates("id").copy()
    frame["date"]=pd.to_datetime(frame.release_date,errors="coerce")
    eligible_date=frame.date.between(plan["release_min"],plan["release_max"])
    frame=frame[eligible_date&frame.vote_count.ge(10)&frame.vote_average.between(0,10)].sort_values(["date","id"])
    prior_ids=set(pd.read_csv(ROOT/"dados/particoes.csv").id)
    assert not prior_ids.intersection(frame.id),"Há filme já usado no teste/treino anterior"
    assert len(frame)>0
    torch.set_num_threads(1)
    oldprep=read(ROOT/"dados/preprocessamento.json");oldprep.update({"numeric":{},"credits":{}})
    newprep=read(final/"dados/preprocessamento.json")
    predictions={};scores={};y=frame.vote_average.to_numpy(dtype="float32")
    for name,folder,run_id,state in [("original",ROOT,original["test_run_id"],oldprep),("tratada",final,frozen["test_run_id"],newprep)]:
        checkpoint=torch.load(folder/"logs"/run_id/"modelo.pt",weights_only=True)
        x,names=transform(frame,state)
        assert names==state["feature_names"]
        model=MLP(checkpoint["n_features"]);model.load_state_dict(checkpoint["model"]);model.eval()
        with torch.no_grad():pred=(model(torch.from_numpy(x))+state["target_mean"]).numpy()
        predictions[name]=pred
    predictions["mediana"]=np.full(len(y),oldprep["train_median"],dtype="float32")
    output=frame[["id","title","release_date","vote_count","source","source_row","runtime"]].copy()
    output["vote_average_target"]=y
    for name,pred in predictions.items():
        residual=pred-y
        scores[name]={"mae":float(np.abs(residual).mean()),"rmse":float(np.sqrt(np.square(residual).mean()))}
        output[f"prediction_{name}"]=pred
        output[f"absolute_error_{name}"]=np.abs(residual)
    output.to_csv(OUT/"predicoes_2026.csv",index=False)
    improvement=scores["original"]["mae"]-scores["tratada"]["mae"]
    result={"n":len(frame),"n_in_date_window_before_vote_filter":int(eligible_date.sum()),
            "date_min":str(frame.date.min().date()),"date_max":str(frame.date.max().date()),
            "scores":scores,"mae_improvement_same_films":improvement,
            "relative_reduction_pct":100*improvement/scores["original"]["mae"],
            "zero_shared_ids_with_all_prior_splits":True,"no_retuning_after_test":True,
            "seed":17,"plan_sha256":sha(OUT/"plano_teste_2026.json"),"frozen_recipe_sha256":sha(final/"receita_congelada.json"),
            "missing_runtime":int(frame.runtime.le(0).sum()),"notes":"Um novo teste temporal em 2026, não nova coleta. Mesmo snapshot retrospectivo e amostra por popularidade."}
    write_json(result_path,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":evaluate()
