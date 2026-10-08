"""Protocolo do PDF: baseline -> grade de LR -> agendas -> confirmação -> teste único."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from treino import ROOT, Config, MLP, SCHEDULES, load_data, metrics, prepare, sha, train, write_json

SEEDS = [17, 29, 43]
SCREEN_STEPS = 800
FULL_STEPS = 2400


def execute(out=ROOT):
    out = Path(out)
    if not (out / "dados/dataset.npz").exists():
        prepare(out=out)
    data = load_data(out)
    plan = {"seeds": SEEDS, "screen_steps": SCREEN_STEPS, "full_steps": FULL_STEPS,
            "batch_size": 128, "metric": "val_mae no último passo", "test": "receita congelada; semente 17 predefinida",
            "baseline": "Adam lr=0.001 constante: referência inicial TMDB, nenhuma receita anterior treinada",
            "controls": "mesmos dados, MLP 3x32 ReLU, inicialização, lotes por semente, weight_decay=0.01 em matrizes, clipping=5",
            "hypotheses": {"lr": "taxas intermediárias equilibram progresso e instabilidade",
                           "schedule": "decaimento final pode reduzir oscilações e melhorar MAE",
                           "confirm": "diferenças de uma semente podem não superar a variação"},
            "choice": "menor média na confirmação; diferença precisa superar desvio pareado para alegar vantagem; se empate, receita mais simples dentro de um desvio pareado da melhor",
            "grid_extension": "multiplicar/dividir por sqrt(10) até melhor LR ser interior; falhas permanecem na grade",
            "source_sha256": sha(__file__)}
    planfile = out / "plano.json"
    if planfile.exists():
        assert json.loads(planfile.read_text(encoding="utf-8")) == plan, "Plano mudou"
    else:
        write_json(planfile, plan)
    def run(run_id, cfg, phase, hypothesis):
        f = out / "logs" / run_id / "resultado.json"
        if f.exists():
            result = json.loads(f.read_text(encoding="utf-8"))
            assert result["source_sha256"] == sha(Path(__file__).with_name("treino.py"))
            assert result["config"] == cfg.__dict__
            return result
        return train(cfg, run_id, phase, hypothesis, out, data)
    base = Config(steps=FULL_STEPS)
    for seed in SEEDS:
        run(f"baseline_s{seed}", replace(base, seed=seed), "baseline", "Estabelecer referência inicial do projeto TMDB")
    best = {}
    for opt in ["adamw", "adam", "sgd", "nesterov", "muon"]:
        grid = list(np.logspace(-4, -2, 5)) if opt in ["adam", "adamw"] else list(np.logspace(-3, -1, 5))
        aux = best["adamw"]["config"]["lr"] if opt == "muon" else .001
        trials = []
        while True:
            for lr in grid:
                if any(np.isclose(t["config"]["lr"],lr,rtol=1e-9,atol=0) for t in trials):
                    continue
                cfg = replace(base, optimizer=opt, lr=float(lr), aux_lr=aux, schedule="warmup_cosine", steps=SCREEN_STEPS)
                tag = f"{lr:.8g}".replace(".", "p").replace("-", "m")
                trials.append(run(f"lr_{opt}_{tag}", cfg, "lr", plan["hypotheses"]["lr"]))
            valid = [t for t in trials if t["status"] == "complete"]
            if not valid:
                raise RuntimeError(f"Todas as taxas divergiram para {opt}")
            winner = min(valid, key=lambda r: r["val_mae"])
            lr = winner["config"]["lr"]
            if np.isclose(lr,min(grid),rtol=1e-9,atol=0):
                grid.append(min(grid)/np.sqrt(10))
            elif np.isclose(lr,max(grid),rtol=1e-9,atol=0):
                grid.append(max(grid)*np.sqrt(10))
            else:
                best[opt] = winner
                break
            if len(grid)>20:
                raise RuntimeError("Grade continua na borda após 20 valores; requer diagnóstico")
    write_json(out / "selecao_taxas.json", best)
    selected_opts = sorted(best, key=lambda o:best[o]["val_mae"])[:2]
    if "muon" not in selected_opts:
        selected_opts.append("muon")
    schedules = []
    for opt in selected_opts:
        for schedule in SCHEDULES:
            cfg = Config(**best[opt]["config"])
            schedules.append(run(f"agenda_{opt}_{schedule}", replace(cfg,schedule=schedule), "schedule", plan["hypotheses"]["schedule"]))
    candidates = sorted([r for r in schedules if r["status"]=="complete"],key=lambda r:r["val_mae"])[:3]
    write_json(out / "candidatos.json", candidates)
    confirmation = []
    for candidate in candidates:
        cfg = Config(**candidate["config"])
        for seed in SEEDS:
            confirmation.append(run(f"confirm_{cfg.optimizer}_{cfg.schedule}_s{seed}", replace(cfg,seed=seed,steps=FULL_STEPS), "confirm", plan["hypotheses"]["confirm"]))
    # Para painel: melhor Muon na triagem, sob o orçamento completo, se não confirmado.
    muon = min([r for r in schedules if r["config"]["optimizer"]=="muon" and r["status"]=="complete"],key=lambda r:r["val_mae"])
    mc = Config(**muon["config"])
    if not any(r["config"]["optimizer"]=="muon" and r["config"]["schedule"]==mc.schedule for r in confirmation):
        run("painel_muon_s17", replace(mc,steps=FULL_STEPS), "panel", "Confirmar sinais do melhor Muon da triagem no orçamento completo; não participa da seleção")
    # Controle diagnóstico predefinido: somente LR difere da baseline.
    run("diagnostico_adam_lr1_s17", replace(base,lr=1.0), "diagnostic", "Teste de estresse: LR 1000x maior provoca saltos de perda/gradiente, mesmo com clipping")
    summaries = []
    for candidate in candidates:
        cfg = candidate["config"]
        runs = [r for r in confirmation if r["config"]["optimizer"]==cfg["optimizer"] and r["config"]["schedule"]==cfg["schedule"]]
        if len(runs)!=3 or any(r["status"]!="complete" for r in runs):
            continue
        values = [r["val_mae"] for r in runs]
        summaries.append({"optimizer":cfg["optimizer"],"schedule":cfg["schedule"], "mean":float(np.mean(values)),
                          "std":float(np.std(values,ddof=1)),"values":values,"run_ids":[r["run_id"] for r in runs]})
    summaries.sort(key=lambda r:r["mean"])
    if not summaries:
        raise RuntimeError("Nenhuma configuração completou as três sementes")
    leader = summaries[0]
    equivalent = [r for r in summaries if r["mean"]-leader["mean"] <= float(np.std(np.array(r["values"])-leader["values"],ddof=1))+1e-12]
    simplicity = {"constant":0,"cosine":1,"step":2,"warmup_cosine":3}
    chosen = min(equivalent,key=lambda r:(r["optimizer"]=="muon", simplicity[r["schedule"]],r["mean"]))
    frozen = {"confirmation":summaries,"selected":chosen,"lowest_mean":leader,
              "tie_rule":"diferença média <= desvio amostral das diferenças pareadas; heuristicamente indistinguíveis com 3 sementes",
              "test_run_id":chosen["run_ids"][0],"test_seed_predefined":17,
              "data_sha256":data[2]["data_sha256"],"training_source_sha256":sha(Path(__file__).with_name("treino.py"))}
    write_json(out / "receita_congelada.json", frozen)
    print(json.dumps(frozen,ensure_ascii=False,indent=2),flush=True)


def final_test(out=ROOT):
    out = Path(out)
    result_path = out / "teste_final.json"
    if result_path.exists():
        raise FileExistsError("Teste já avaliado. Consulte teste_final.json; não reabrir para escolher receitas.")
    frozen = json.loads((out/"receita_congelada.json").read_text(encoding="utf-8"))
    data, prep, audit, ids = load_data(out,test=True)
    assert frozen["data_sha256"] == audit["data_sha256"]
    torch.set_num_threads(1)
    checkpoint = torch.load(out/"logs"/frozen["test_run_id"]/"modelo.pt",weights_only=True)
    model = MLP(checkpoint["n_features"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    result = metrics(model,data["x_test"],data["y_test"],prep["target_mean"])
    residual = data["y_test"]-prep["train_median"]
    baseline = {"mae":residual.abs().mean().item(),"rmse":residual.square().mean().sqrt().item()}
    with torch.no_grad():
        pred = model(data["x_test"])+prep["target_mean"]
    pd.DataFrame({"id":ids["test"],"vote_average":data["y_test"].numpy(),"prediction":pred.numpy(),"absolute_error":(pred-data["y_test"]).abs().numpy()}).to_csv(out/"predicoes_teste.csv",index=False)
    write_json(result_path,{"run_id":frozen["test_run_id"],"recipe_sha256":sha(out/"receita_congelada.json"),
                            "n":len(pred),"model":result,"constant_train_median":baseline,
                            "constant_value":prep["train_median"],"prediction_min":pred.min().item(),"prediction_max":pred.max().item()})
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test",action="store_true")
    parser.add_argument("--out",type=Path,default=ROOT)
    args=parser.parse_args()
    final_test(args.out) if args.test else execute(args.out)
