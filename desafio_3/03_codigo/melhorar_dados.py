"""Estudo adicional de atributos; usa treino/validação e não reabre o teste de 2023–2025."""
from __future__ import annotations
import argparse
import ast
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import shutil
import unicodedata

import numpy as np
import pandas as pd
import torch

from treino import ROOT, DATA, Config, MLP, load_data, sha, train, write_json

OUT = ROOT.parent / "rodada_tratada"


def resolve_folder(folder):
    """Localiza registros antigos sem reescrever a proveniência congelada."""
    path = Path(folder)
    if path.parts[0] == "melhoria_dados":
        return OUT.joinpath(*path.parts[1:])
    return ROOT.parent / path
SEEDS = [17, 29, 43]
RECIPE = Config(optimizer="adamw", lr=10**-2.5, schedule="constant", steps=2400)
LIMITS = {"production_companies":64, "director":64, "cast":128}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def development_frame():
    """Mesmas linhas canônicas da entrega original, sem os IDs de teste."""
    audit=read(ROOT/"dados/auditoria.json")
    for f in audit["files"]:
        assert sha(DATA/f["file"])==f["sha256"], "CSV original mudou"
    parts=pd.read_csv(ROOT/"dados/particoes.csv")
    parts=parts[parts.split!="test"].copy()
    raw=pd.concat([pd.read_csv(DATA/f["file"]).assign(source=f["file"],source_row=lambda d:np.arange(len(d)))
                   for f in audit["files"]],ignore_index=True)
    result=parts[["id","source","source_row","split"]].merge(raw,on=["id","source","source_row"],validate="one_to_one")
    result["date"]=pd.to_datetime(result.release_date)
    result=result.sort_values(["date","id"]).reset_index(drop=True)
    assert result.id.is_unique and result.date.dt.year.max()==2022
    return result


def names(value):
    if pd.isna(value):return []
    return sorted({unicodedata.normalize("NFKC"," ".join(s.split())).casefold()
                   for s in str(value).split(",") if s.strip()})


def fit_features(tr, numeric, credits):
    """Não recebe validação ou teste: toda estatística e vocabulário vem de tr."""
    genres=sorted({int(g) for s in tr.genre_ids for g in ast.literal_eval(s)})
    counts=tr.original_language.value_counts()
    languages=sorted(counts[counts>=100].index.tolist())
    state={"genres":genres,"languages_min100_train":languages,
           "year_mean":float(tr.date.dt.year.mean()),"year_std":float(tr.date.dt.year.std(ddof=0)),
           "target_mean":float(tr.vote_average.mean()),"train_median":float(tr.vote_average.median()),
           "numeric":{},"credits":{},"fit_split":"train"}
    for col in numeric:
        values=pd.to_numeric(tr[col],errors="coerce").astype(float)
        valid=values.where(np.isfinite(values)&values.gt(0))
        med=float(valid.median())
        log=np.log1p(valid.fillna(med).to_numpy())
        state["numeric"][col]={"missing_rule":"nonfinite or <=0", "median_positive":med,
                               "log_mean":float(log.mean()),"log_std":float(log.std()),
                               "n_missing_train":int(valid.isna().sum()),
                               "positive_quantiles":{str(q):float(valid.quantile(q)) for q in [0,.01,.5,.99,1]}}
    for col in credits:
        counter=Counter(n for s in tr[col] for n in names(s))
        vocab=[k for k,v in sorted(counter.items(),key=lambda kv:(-kv[1],kv[0])) if v>=20][:LIMITS[col]]
        state["credits"][col]={"vocabulary":vocab,"min_document_frequency":20,"max_size":LIMITS[col],
                                "training_counts":{n:counter[n] for n in vocab},"unique_training_names":len(counter)}
    return state


def transform(f,state):
    gs=f.genre_ids.map(lambda s:set(ast.literal_eval(s)))
    genres=state["genres"];languages=state["languages_min100_train"]
    month=f.date.dt.month.to_numpy()
    columns=[(f.date.dt.year.to_numpy()-state["year_mean"])/state["year_std"],
             np.sin(2*np.pi*month/12),np.cos(2*np.pi*month/12)]
    feature_names=["year_z","month_sin","month_cos"]
    columns += [[float(g in s) for s in gs] for g in genres]
    feature_names += [f"genre_{g}" for g in genres]
    columns += [[float(not s) for s in gs],[float(any(g not in genres for g in s)) for s in gs]]
    feature_names += ["genre_missing","genre_unknown"]
    columns += [(f.original_language==lang).to_numpy().astype(float) for lang in languages]
    columns += [(~f.original_language.isin(languages)).to_numpy().astype(float)]
    feature_names += [f"lang_{lang}" for lang in languages]+["lang_other"]
    for col,s in state["numeric"].items():
        v=pd.to_numeric(f[col],errors="coerce").to_numpy(dtype=float)
        missing=(~np.isfinite(v))|(v<=0)
        v=np.where(missing,s["median_positive"],v)
        columns += [(np.log1p(v)-s["log_mean"])/max(s["log_std"],1e-12),missing.astype(float)]
        feature_names += [f"{col}_log_z",f"{col}_missing"]
    for col,s in state["credits"].items():
        vocabulary=s["vocabulary"];vocab=set(vocabulary)
        lists=f[col].map(names)
        columns += [[float(n in ns) for ns in lists] for n in vocabulary]
        columns += [[float(not ns) for ns in lists],[float(any(n not in vocab for n in ns)) for ns in lists]]
        feature_names += [f"{col}::{n}" for n in vocabulary]+[f"{col}_missing",f"{col}_rare_or_unseen"]
    matrix=np.column_stack(columns).astype("float32")
    assert np.isfinite(matrix).all()
    return matrix,feature_names


def prepare_variant(frame,folder,numeric=(),credits=(),train_votes=10,window="2021_2022"):
    folder=Path(folder);dest=folder/"dados";dest.mkdir(parents=True,exist_ok=True)
    if window=="2019_2020":
        f=frame[frame.date.dt.year<=2020].copy()
        f["split"]=np.where(f.date.dt.year<=2018,"train","val")
    else:f=frame.copy()
    f=f[(f.split!="train")|f.vote_count.ge(train_votes)].copy()
    tr=f[f.split=="train"]
    state=fit_features(tr,numeric,credits)
    state.update({"numeric_fields":list(numeric),"credit_fields":list(credits),"train_min_votes":train_votes,
                  "validation_min_votes":10,"window":window,"preparation_source_sha256":sha(__file__),
                  "test_status":"2023-2025 already exposed; no test tensors or metrics in this study"})
    arrays={};splitstats={}
    for split in ["train","val"]:
        subset=f[f.split==split]
        x,features=transform(subset,state)
        arrays[f"x_{split}"]=x
        arrays[f"y_{split}"]=subset.vote_average.to_numpy(dtype="float32")
        arrays[f"id_{split}"]=subset.id.to_numpy(dtype="int64")
        state["feature_names"]=features
        splitstats[split]={"n":len(subset),"date_min":str(subset.date.min().date()),"date_max":str(subset.date.max().date()),
                           "numeric_missing":{col:int((pd.to_numeric(subset[col],errors="coerce").fillna(0)<=0).sum()) for col in numeric},
                           "no_known_credit":{col:int(subset[col].map(lambda s:not set(names(s)).intersection(meta["vocabulary"])).sum()) for col,meta in state["credits"].items()}}
    np.savez_compressed(dest/"dataset.npz",**arrays)
    state["dataset_npz_sha256"]=sha(dest/"dataset.npz")
    audit=read(ROOT/"dados/auditoria.json")
    audit.update({"splits":splitstats,"n_features":len(features),"eligible_development":len(f),"test_not_included":True,
                  "excluded_inputs":["vote_average","vote_count","revenue","popularity","id","imdb_id","title","original_title"],
                  "study_transformation":state})
    f[["id","title","release_date","split","source","source_row","vote_count"]].to_csv(dest/"particoes.csv",index=False)
    write_json(dest/"preprocessamento.json",state);write_json(dest/"auditoria.json",audit)
    return state


def fix_commands(folder):
    """O harness original usa ROOT no comando; registramos aqui o --out explícito."""
    folder=Path(folder);csvpath=folder/"experimentos.csv"
    if not csvpath.exists():return
    df=pd.read_csv(csvpath)
    relative=folder.relative_to(ROOT.parent.parent).as_posix()
    for idx,row in df.iterrows():
        rid=row.run_id
        command=f'python 03_codigo/reproduzir.py --config {relative}/logs/{rid}/config.json --dados {relative}/dados'
        df.loc[idx,"command"]=command
        for filename in ["config.json","resultado.json"]:
            path=folder/"logs"/rid/filename
            saved=read(path);saved["command"]=command;write_json(path,saved)
    df.to_csv(csvpath,index=False)


def run_variant(frame,name,numeric=(),credits=(),train_votes=10,window="2021_2022",phase="features"):
    folder=OUT/"variantes"/name
    state=prepare_variant(frame,folder,numeric,credits,train_votes,window)
    dataset=load_data(folder)
    rows=[]
    for seed in SEEDS:
        rid=f"{name}_s{seed}"
        result=folder/"logs"/rid/"resultado.json"
        if result.exists():
            row=read(result)
            assert read(folder/"logs"/rid/"config.json")["dataset_npz_sha256"]==state["dataset_npz_sha256"]
        else:
            row=train(replace(RECIPE,seed=seed),rid,phase,f"Avaliar atributos: numeric={list(numeric)}, credits={list(credits)}, votos_treino={train_votes}; janela={window}",folder,dataset)
        rows.append(row)
    fix_commands(folder)
    assert all(r["status"]=="complete" for r in rows)
    summary={"name":name,"numeric":list(numeric),"credits":list(credits),"train_votes":train_votes,"window":window,
             "n_features":len(state["feature_names"]),"n_train":dataset[2]["splits"]["train"]["n"],
             "n_val":dataset[2]["splits"]["val"]["n"],"values":[r["val_mae"] for r in rows],
             "mean":float(np.mean([r["val_mae"] for r in rows])),"std":float(np.std([r["val_mae"] for r in rows],ddof=1)),
             "folder":folder.relative_to(ROOT.parent).as_posix(),"run_ids":[r["run_id"] for r in rows]}
    write_json(folder/"resumo.json",summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return summary


def choose(summaries):
    best=min(summaries,key=lambda r:r["mean"])
    close=[r for r in summaries if r["mean"]-best["mean"]<=np.std(np.array(r["values"])-best["values"],ddof=1)+1e-12]
    return min(close,key=lambda r:(r["n_features"],r["mean"]))


def gain(a,b):
    diff=np.array(a["values"])-b["values"]
    return {"mean":float(diff.mean()),"std":float(diff.std(ddof=1)),"values":diff.tolist()}


def validation_predictions(folder,run_id):
    """Somente validação. Salva erros para auditoria por cobertura e votos."""
    folder=Path(folder);data,prep,audit,ids=load_data(folder)
    ckpt=torch.load(folder/"logs"/run_id/"modelo.pt",weights_only=True)
    torch.set_num_threads(1)
    model=MLP(ckpt["n_features"]);model.load_state_dict(ckpt["model"]);model.eval()
    with torch.no_grad():prediction=model(data["x_val"])+prep["target_mean"]
    f=pd.DataFrame({"id":ids["val"],"y":data["y_val"].numpy(),"prediction":prediction.numpy()})
    f["absolute_error"]=(f.prediction-f.y).abs()
    f.to_csv(folder/f"validacao_{run_id}.csv",index=False)
    return f


def study():
    OUT.mkdir(exist_ok=True)
    plan={"motivation":"Usuário pediu redução de MAE e tratamento dos metadados disponíveis",
          "original_validation_mae":.5619986852010092,"metric":"MAE no último passo; menor é melhor",
          "test_policy":"Não reavaliar 2023–2025; exposto na versão anterior. Melhorias medidas na validação, sem novo teste intacto.",
          "controls":{"recipe":RECIPE.__dict__,"seeds":SEEDS,"validation_years":[2021,2022],"validation_min_votes":10},
          "numeric_sequence":["base","runtime com mediana + log1p + z + ausência","runtime e budget com o mesmo tratamento"],
          "credits":"Testar estúdios, diretores e elenco separadamente sobre a representação numérica selecionada; combinar apenas blocos cujo ganho supere desvio pareado",
          "vocab_limits":LIMITS,"credit_min_df":20,
          "vote_sensitivity":">=50 apenas no treino; avaliar nos mesmos 1274 filmes >=10 votos; não escolher universo mais fácil de validação",
          "selection":"menor média; escolher menor dimensão entre receitas a até um desvio pareado da melhor",
          "secondary_window":"base e representação selecionada: treino até 2018 / validação 2019–2020; sem buscar alternativas nessa janela",
          "finish":"congelar atributos, repetir protocolo D3 com todos os otimizadores/grades/agendas/sementes no novo tensor; não abrir teste",
          "preparation_code_sha256":sha(__file__)}
    if (OUT/"plano_tratamento.json").exists():
        assert read(OUT/"plano_tratamento.json")==plan,"Plano já salvo difere"
    else:write_json(OUT/"plano_tratamento.json",plan)
    frame=development_frame()
    results=[]
    for name,columns in [("base",()),("duracao",("runtime",)),("producao",("runtime","budget"))]:
        results.append(run_variant(frame,name,numeric=columns))
    # A nova base deve reproduzir exatamente os atributos e métricas antigos.
    with np.load(OUT/"variantes/base/dados/dataset.npz") as a,np.load(ROOT/"dados/dataset.npz") as b:
        for split in ["train","val"]:
            for field in ["x","y","id"]:np.testing.assert_array_equal(a[f"{field}_{split}"],b[f"{field}_{split}"])
    old=read(ROOT/"receita_congelada.json")["selected"]["values"]
    assert results[0]["values"]==old
    numeric=choose(results)
    additions=[]
    for name,col in [("estudios","production_companies"),("diretores","director"),("elenco","cast")]:
        r=run_variant(frame,name,numeric=numeric["numeric"],credits=[col]);results.append(r)
        g=gain(numeric,r)
        if g["mean"]>g["std"] and g["mean"]>0:additions.append(col)
    if len(additions)>=2:
        results.append(run_variant(frame,"creditos_combinados",numeric=numeric["numeric"],credits=additions))
    selected=choose(results)
    strict=run_variant(frame,"votos50_treino",numeric=selected["numeric"],credits=selected["credits"],train_votes=50,phase="vote_sensitivity")
    results.append(strict)
    strict_gain=gain(selected,strict)
    if strict_gain["mean"]>strict_gain["std"] and strict_gain["mean"]>0:selected=strict
    write_json(OUT/"selecao_atributos.json",{"results":results,"selected":selected,"numeric_selected":numeric,
                                                   "gain_vs_base":gain(results[0],selected),"test_not_evaluated":True})
    # Janela secundária é uma verificação de estabilidade, não outro conjunto de busca.
    secondary_base=run_variant(frame,"janela_base",window="2019_2020",phase="temporal_check")
    secondary_selected=run_variant(frame,"janela_tratada",numeric=selected["numeric"],credits=selected["credits"],
                                    train_votes=selected["train_votes"],window="2019_2020",phase="temporal_check")
    write_json(OUT/"janela_secundaria.json",{"base":secondary_base,"treated":secondary_selected,"gain":gain(secondary_base,secondary_selected),
                                                   "interpretation":"Corroboração histórica; esses anos integravam o treino anterior e não são um novo teste intocado."})
    for r in results:
        for rid in r["run_ids"]:validation_predictions(resolve_folder(r["folder"]),rid)
    final=OUT/"protocolo_final"
    final.mkdir(exist_ok=True)
    if not (final/"dados").exists():shutil.copytree(resolve_folder(selected["folder"])/"dados",final/"dados")
    write_json(final/"status_avaliacao.json",{"scope":"Novo protocolo D3 nos atributos congelados após ablação",
                                             "baseline":"Mesmo Adam 0.001 constante da referência inicial, agora nos novos atributos; separa efeito de dados do de otimizador",
                                             "test_evaluated":False,"reason":"2023–2025 já visto; não reinterpretar como teste intacto",
                                             "selected_features":selected})
    import protocolo
    protocolo.execute(final)
    fix_commands(final)
    gather()


def gather():
    frames=[]
    for p in sorted(OUT.rglob("experimentos.csv")):
        if p.parent==OUT:continue
        df=pd.read_csv(p);df.insert(0,"folder",p.parent.relative_to(ROOT.parent).as_posix());frames.append(df)
    pd.concat(frames,ignore_index=True).to_csv(OUT/"experimentos.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gather",action="store_true")
    args=parser.parse_args()
    gather() if args.gather else study()
