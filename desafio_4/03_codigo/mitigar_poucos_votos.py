"""Testa reamostragem e suavização dos rótulos de treino com partições fixas."""
from __future__ import annotations

import argparse
from pathlib import Path
import statistics

import pandas as pd
import torch

from experimentar import CODE, PLAN, sha, write_json
from explorar_mae import Dataset, OUT, RESULTS, errors, read_json
from treino import MLP, train

STUDY = CODE / "plano_poucos_votos.json"
OUTPUT = RESULTS / "poucos_votos"
SEEDS = (17, 29, 43)
VARIANTS = ("peso2_10mais", "suavizacao5")


def adjust(data, meta, variant):
    x, y = data
    votes = torch.tensor(meta["vote_count"].to_numpy(), dtype=y.dtype)
    many = votes >= 10
    if variant == "peso2_10mais":
        return (torch.cat((x, x[many])), torch.cat((y, y[many]))), {}
    prior = y[many].mean().item()
    smoothed = (votes * y + 5 * prior) / (votes + 5)
    return (x, smoothed), {"media_prior": prior}


def run(data, plan, output, variant, seed):
    train_data, meta = data.get("train", "base")
    val_data, val_meta = data.get("val", "base")
    adjusted, info = adjust(train_data, meta, variant)
    model, record, curves = train(adjusted, val_data, "muon", seed, plan)
    if record["situacao"] != "complete":
        raise RuntimeError(record["situacao"])
    run_id = f"{variant}/s{seed}"
    folder = output / "logs" / run_id
    folder.mkdir(parents=True)
    details = {
        "execucao": run_id, "variante": variant, **record, **info,
        "filmes_treino": len(train_data[1]), "linhas_treino": len(adjusted[1]),
        "validacao": errors(model, val_data, val_meta, record["media_treino"]),
        "comando": f"python mitigar_poucos_votos.py --execucao {run_id} --saida reproducoes/votos_{variant}_s{seed}",
    }
    write_json(folder / "resultado.json", details)
    pd.DataFrame(curves).to_csv(folder / "curvas.csv", index=False)
    torch.save(model.state_dict(), folder / "modelo.pt")
    print(f"{run_id} MAE={record['mae_validacao']:.6f}", flush=True)
    return details


def summarize(records):
    return {
        label: {
            "media": statistics.mean(row["validacao"][label]["mae"] for row in records),
            "por_semente": {str(row["semente"]): row["validacao"][label]["mae"] for row in records},
            "filmes": records[0]["validacao"][label]["filmes"],
        }
        for label in ("todos", "1_a_9", "10_mais")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, default=OUTPUT)
    parser.add_argument("--execucao", choices=[f"{name}/s{seed}" for name in VARIANTS for seed in SEEDS])
    args = parser.parse_args()
    plan = read_json(PLAN)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = Dataset(RESULTS / "dados", OUT / "titulos", "aleatorio")
    args.saida.mkdir(parents=True)
    write_json(args.saida / "proveniencia.json", {
        "plano": read_json(STUDY), "treino": plan, "torch": str(torch.__version__),
        "codigo_sha256": {path.name: sha(path) for path in (
            Path(__file__), STUDY, PLAN, CODE / "treino.py", CODE / "explorar_mae.py", CODE / "experimentar.py")},
        "dados_sha256": {path.name: sha(path) for path in sorted(data.root.iterdir()) if path.is_file()},
    })
    if args.execucao:
        variant, seed = args.execucao.split("/")
        run(data, plan, args.saida, variant, int(seed[1:]))
        return

    baseline = [
        read_json(OUT / "logs" / "confirmacao" / "aleatorio" / "base" / f"s{seed}" / "resultado.json")
        for seed in SEEDS
    ]
    records = {variant: [run(data, plan, args.saida, variant, seed) for seed in SEEDS] for variant in VARIANTS}
    pd.DataFrame([row for runs in records.values() for row in runs]).drop(columns="validacao").to_csv(
        args.saida / "experimentos.csv", index=False,
    )
    summary = {variant: summarize(rows) for variant, rows in {"base": baseline, **records}.items()}
    base = summary["base"]["todos"]
    gains = {
        variant: {seed: value - summary[variant]["todos"]["por_semente"][seed]
                  for seed, value in base["por_semente"].items()}
        for variant in VARIANTS
    }
    eligible = [variant for variant in VARIANTS if statistics.mean(gains[variant].values()) >= 0.005
                and sum(gain > 0 for gain in gains[variant].values()) >= 2]
    chosen = min(eligible, key=lambda variant: summary[variant]["todos"]["media"], default="base")
    write_json(args.saida / "validacao.json", {
        "mae": summary, "ganho_pareado": gains, "escolhida": chosen,
    })
    if chosen != "base":
        folder = args.saida / "logs" / chosen / "s17"
        result = read_json(folder / "resultado.json")
        test, test_meta = data.get("test", "base")
        model = MLP(result["entradas"])
        model.load_state_dict(torch.load(folder / "modelo.pt", weights_only=True))
        write_json(args.saida / "teste.json", {
            "base": read_json(OUT / "teste_retrospectivo.json")["aleatorio"]["comparacao"]["base"],
            chosen: errors(model, test, test_meta, result["media_treino"]),
        })


if __name__ == "__main__":
    main()
