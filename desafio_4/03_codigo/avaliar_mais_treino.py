"""Compara tamanhos de treino e de orçamento com o mesmo teste do D4."""
from __future__ import annotations

import argparse
from pathlib import Path
import statistics

import numpy as np
import pandas as pd
import torch

from experimentar import CODE, PLAN, load_partition, project, sha, write_json
from final_10_votos import OUT as FINAL, RESULTS, read_json
from refinar_mlp import paired_interval, predict, summarize
from treino import MLP, train

SPEC = CODE / "plano_mais_treino.json"
OUT = RESULTS / "mais_treino"
DATA = FINAL / "dados" / "aleatorio"
BASE = FINAL / "logs" / "aleatorio" / "muon_sem_pessoas"


def load(split, table):
    data, names = load_partition(DATA / f"{split}.npz")
    x, y = project(data, names, "muon_sem_pessoas")
    films = table.loc[table.split.eq(split)]
    if x.shape != (len(films), 98) or not np.array_equal(y.numpy(), films.vote_average.to_numpy(dtype=np.float32)):
        raise ValueError(f"Partição desalinhada: {split}")
    return x, y


def datasets(table, plan):
    old = load("train", table)
    addition = load("val", table)
    combined = tuple(torch.cat(values) for values in zip(old, addition, strict=True))
    original_steps = plan["passos"]
    scaled_steps = round(original_steps * len(combined[0]) / len(old[0]))
    return {
        "referencia": (old, original_steps),
        "mais_dados": (combined, original_steps),
        "mais_passos": (old, scaled_steps),
        "mais_dados_e_passos": (combined, scaled_steps),
    }


def run(output, plan, table, study, recipe):
    data = datasets(table, plan)
    monitor = tuple(values[:2048] for values in data["referencia"][0])
    rows = []
    for name, (training, steps) in data.items():
        if name == "referencia" or (recipe and name != recipe):
            continue
        for seed in study["sementes"]:
            model, config, curve = train(training, monitor, "muon", seed, {**plan, "passos": steps})
            if config["situacao"] != "complete":
                raise RuntimeError(config["situacao"])
            folder = output / "logs" / name / f"s{seed}"
            folder.mkdir(parents=True, exist_ok=False)
            config["mae_monitor_treino"] = config.pop("mae_validacao")
            config["mse_monitor_treino"] = config.pop("mse_validacao")
            config.update({"variante": name, "filmes_treino": len(training[0]),
                           "passagens_equivalentes": steps * plan["lote"] / len(training[0])})
            torch.save(model.state_dict(), folder / "modelo.pt")
            write_json(folder / "resultado.json", config)
            pd.DataFrame(curve).rename(columns={"val_mae": "monitor_mae", "val_mse": "monitor_mse"}).to_csv(
                folder / "curvas.csv", index=False,
            )
            rows.append(config)
            print(f"{name}/s{seed}: {len(training[0])} filmes, {steps} passos", flush=True)
    pd.DataFrame(rows).to_csv(output / "experimentos.csv", index=False)


def assess(output, plan, table, study):
    data = datasets(table, plan)
    x, _ = load("test", table)
    films = table.loc[table.split.eq("test")].copy()
    y = films.vote_average.to_numpy()
    outcomes = {}
    for name, (training, steps) in data.items():
        predictions = []
        metrics = {}
        median = float(np.median(training[1].numpy()))
        for seed in study["sementes"]:
            folder = BASE / f"s{seed}" if name == "referencia" else output / "logs" / name / f"s{seed}"
            config = read_json(folder / "resultado.json")
            model = MLP(x.shape[1])
            model.load_state_dict(torch.load(folder / "modelo.pt", weights_only=True))
            pred = predict(model, x, config["media_treino"])
            predictions.append(pred)
            films[f"{name}_s{seed}"] = pred
            metrics[str(seed)] = summarize(y, pred, median)
        outcomes[name] = {
            "filmes_treino": len(training[0]), "passos": steps,
            "passagens_equivalentes": steps * plan["lote"] / len(training[0]),
            "mae_medio": statistics.mean(row["mae"] for row in metrics.values()),
            "por_semente": metrics,
        }
        errors = np.abs(np.stack(predictions) - y).mean(axis=0)
        if name == "referencia":
            baseline = errors
        else:
            outcomes[name]["ganho_pareado"] = paired_interval(baseline, errors, np.zeros_like(y))
    films.to_csv(output / "predicoes_teste.csv", index=False)
    write_json(output / "teste_retrospectivo.json", {"filmes_teste": len(films), "comparacao": outcomes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, default=OUT)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--teste", action="store_true")
    action.add_argument("--receita", choices=("mais_dados", "mais_passos", "mais_dados_e_passos"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan, study = read_json(PLAN), read_json(SPEC)
    table = pd.read_csv(DATA / "particoes.csv")
    if not table.id.is_unique or not table.vote_count.ge(10).all():
        raise ValueError("Esperadas partições sem IDs repetidos, todas com 10+ votos")
    if args.teste:
        assess(args.saida, plan, table, study)
        return

    args.saida.mkdir(parents=True, exist_ok=False)
    write_json(args.saida / "proveniencia.json", {
        "plano": study, "torch": str(torch.__version__),
        "sha256_codigo": {name: sha(CODE / name) for name in (
            Path(__file__).name, SPEC.name, PLAN.name, "treino.py", "experimentar.py", "refinar_mlp.py",
        )},
        "sha256_dados": {name: sha(DATA / name) for name in ("train.npz", "val.npz", "particoes.csv")},
    })
    run(args.saida, plan, table, study, args.receita)


if __name__ == "__main__":
    main()
