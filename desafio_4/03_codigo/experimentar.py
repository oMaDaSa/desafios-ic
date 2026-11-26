"""Prepara a base, compara receitas na validação e avalia os modelos escolhidos."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np
import pandas as pd
import torch

from preparar_dados import PEOPLE_PREFIXES, SOURCE, prepare, read_movies, stratified_split, temporal_split
from treino import MLP, evaluate, train

CODE = Path(__file__).resolve().parent
PLAN = CODE / "plano.json"
PROTOCOLS = ("aleatorio", "temporal")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_partitions(destination, metadata, features):
    destination.mkdir(parents=True)
    metadata.to_csv(destination / "particoes.csv", index=False)
    for split in ("train", "val", "test"):
        mask = metadata["split"].eq(split)
        rows = metadata.loc[mask]
        np.savez_compressed(
            destination / f"{split}.npz",
            names=features.columns.to_numpy(dtype=str),
            x=features.loc[mask].to_numpy(dtype=np.float32),
            y=rows["vote_average"].to_numpy(dtype=np.float32),
        )


def prepare_all(source, output, plan):
    movies, audit = read_movies(source, plan)
    audit["sha256_csv"] = {path.name: sha(path) for path in sorted(source.glob("tmdb_movies_*.csv"))}
    write_json(output / "auditoria.json", audit)
    splits = {
        "aleatorio": stratified_split(movies["vote_average"], plan["semente_divisao"]),
        "temporal": temporal_split(movies["release_date"], plan),
    }
    for protocol, split in splits.items():
        metadata, features, settings = prepare(movies, split)
        dest = output / "dados" / protocol
        save_partitions(dest, metadata, features)
        write_json(dest / "preprocessamento.json", settings)


def load_partition(path):
    with np.load(path, allow_pickle=False) as data:
        return (torch.from_numpy(data["x"]), torch.from_numpy(data["y"])), data["names"].tolist()


def project(data, names, recipe):
    if recipe.endswith("_com_pessoas"):
        return data
    x, y = data
    mask = [not name.startswith(PEOPLE_PREFIXES) for name in names]
    return x[:, mask], y


def run_one(protocol, recipe, seed, partitions, output, plan):
    data = partitions / protocol
    train_data, names = load_partition(data / "train.npz")
    val_data, val_names = load_partition(data / "val.npz")
    if names != val_names:
        raise ValueError("As colunas do treino e da validação precisam coincidir")
    optimizer = recipe.split("_", 1)[0]
    model, summary, curves = train(
        project(train_data, names, recipe), project(val_data, names, recipe), optimizer, seed, plan
    )
    run_id = f"{protocol}/{recipe}/s{seed}"
    target = output / "logs" / run_id
    target.mkdir(parents=True)
    result = {
        "execucao": run_id,
        "protocolo": protocol,
        "receita": recipe,
        **summary,
        "curvas": f"logs/{run_id}/curvas.csv",
        "comando": f"python experimentar.py --preparados ../04_resultados/dados --execucao {run_id} --saida reproducoes/{protocol}_{recipe}_s{seed}",
    }
    pd.DataFrame(curves).to_csv(target / "curvas.csv", index=False)
    if result["situacao"] == "complete":
        torch.save(model.state_dict(), target / "modelo.pt")
    write_json(target / "resultado.json", result)
    print(f"{run_id}  MAE={result['mae_validacao']}  {result['situacao']}", flush=True)
    return result


def choose(results, plan):
    comparison = {}
    for recipe in plan["ordem_simplicidade"]:
        rows = [row for row in results if row["receita"] == recipe]
        values = [row["mae_validacao"] for row in rows]
        if len(values) == len(plan["sementes_treino"]) and all(value is not None for value in values):
            comparison[recipe] = {
                "mae_medio": statistics.mean(values),
                "desvio_amostral": statistics.stdev(values),
                "por_semente": {str(row["semente"]): row["mae_validacao"] for row in rows},
                "entradas": rows[0]["entradas"],
                "parametros": rows[0]["parametros"],
            }
    best = min(comparison, key=lambda recipe: comparison[recipe]["mae_medio"])
    threshold = comparison[best]["mae_medio"] + plan["tolerancia_mae"]
    selected = next(recipe for recipe, item in comparison.items() if item["mae_medio"] <= threshold)
    return {"comparacao": comparison, "menor_mae": best, "escolhida": selected,
            "semente_teste": plan["semente_teste"]}


def assess_test(protocol, selection, partitions, output):
    data = partitions / protocol
    recipe, seed = selection["escolhida"], selection["semente_teste"]
    checkpoint = output / "logs" / protocol / recipe / f"s{seed}"
    trained = json.loads((checkpoint / "resultado.json").read_text(encoding="utf-8"))
    test_data, names = load_partition(data / "test.npz")
    x, y = project(test_data, names, recipe)
    model = MLP(x.shape[1])
    model.load_state_dict(torch.load(checkpoint / "modelo.pt", weights_only=True))
    model.eval()
    meta = pd.read_csv(data / "particoes.csv")
    test_meta = meta.loc[meta["split"].eq("test")]
    median = float(meta.loc[meta["split"].eq("train"), "vote_average"].median())
    center = trained["media_treino"]
    metrics = evaluate(model, x, y, center)
    residual = (y - median).abs()
    low_votes = test_meta["vote_count"].lt(10).to_numpy(copy=True)
    recent = test_meta["release_date"].ge("2026-01-01").to_numpy(copy=True)
    diagnostics = {}
    for label, mask in (("1_a_9_votos", low_votes), ("10_ou_mais_votos", ~low_votes),
                        ("2026_primeiro_semestre", recent)):
        if mask.any():
            diagnostics[label] = {"filmes": int(mask.sum()), **evaluate(model, x[mask], y[mask], center)}
    return {
        "execucao": trained["execucao"], "filmes": len(y), "mediana_treino": median,
        **metrics, "rmse": metrics["mse"] ** 0.5, "mae_mediana": residual.mean().item(),
        "diagnosticos": diagnostics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fonte", type=Path, default=SOURCE)
    parser.add_argument("--preparados", type=Path, help="Pasta de dados gerados em uma rodada anterior")
    parser.add_argument("--saida", type=Path, required=True, help="Nova pasta de saída")
    parser.add_argument("--execucao", help="Reproduz uma execução, sem abrir o teste")
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    if args.execucao:
        parts = args.execucao.split("/")
        if (len(parts) != 3 or parts[0] not in PROTOCOLS or parts[1] not in plan["ordem_simplicidade"]
                or parts[2] not in [f"s{seed}" for seed in plan["sementes_treino"]]):
            parser.error("A execução deve ser um ID válido do índice, como aleatorio/adam_sem_pessoas/s17")
    args.saida.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    write_json(args.saida / "proveniencia.json", {
        "python": sys.version.split()[0], "torch": str(torch.__version__),
        "numpy": np.__version__, "pandas": pd.__version__, "plano": plan,
        "sha256_codigo": {path.name: sha(path) for path in (*sorted(CODE.glob("*.py")), PLAN)},
    })
    partitions = args.preparados or args.saida / "dados"
    if args.preparados is None:
        prepare_all(args.fonte, args.saida, plan)
    if args.execucao:
        protocol, recipe, seed = parts
        run_one(protocol, recipe, int(seed[1:]), partitions, args.saida, plan)
        return

    runs = [
        run_one(protocol, recipe, seed, partitions, args.saida, plan)
        for protocol in PROTOCOLS
        for recipe in plan["ordem_simplicidade"]
        for seed in plan["sementes_treino"]
    ]
    pd.DataFrame(runs).to_csv(args.saida / "experimentos.csv", index=False)
    selection = {
        protocol: choose([row for row in runs if row["protocolo"] == protocol], plan)
        for protocol in PROTOCOLS
    }
    write_json(args.saida / "selecao_validacao.json", selection)
    tests = {
        protocol: assess_test(protocol, selection[protocol], partitions, args.saida)
        for protocol in PROTOCOLS
    }
    write_json(args.saida / "teste.json", tests)


if __name__ == "__main__":
    main()
