"""Troca apenas a função das três camadas ocultas e mede a validação."""
from __future__ import annotations

import argparse
from pathlib import Path
import statistics

import pandas as pd
import torch

from experimentar import CODE, PLAN, load_partition, project, sha, write_json
from final_10_votos import RESULTS, read_json
from treino import train

REFERENCE = RESULTS / "final_10_votos"
DATA = REFERENCE / "dados" / "aleatorio"
OUTPUT = RESULTS / "ativacoes"
SEEDS = (17, 29, 43)
ALTERNATIVES = ("leaky_relu", "tanh")
STUDY = CODE / "plano_ativacoes.json"


def run(output, activation, seed, train_set, val_set):
    layout = f"{activation}/s{seed}"
    folder = output / "logs" / layout
    folder.mkdir(parents=True)
    model, result, curves = train(train_set, val_set, "muon", seed, read_json(PLAN), activation=activation)
    if result["situacao"] == "complete":
        torch.save(model.state_dict(), folder / "modelo.pt")
    pd.DataFrame(curves).to_csv(folder / "curvas.csv", index=False)
    result.update({
        "execucao": layout, "ativacao": activation,
        "comando": f"python comparar_ativacoes.py --execucao {layout} --saida reproducoes/{activation}_s{seed}",
    })
    write_json(folder / "resultado.json", result)
    print(f"{layout}: {result['mae_validacao']} ({result['situacao']})", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, default=OUTPUT)
    parser.add_argument("--dados", type=Path, default=DATA, help="Pasta que contém train.npz e val.npz")
    parser.add_argument("--referencia", type=Path, default=REFERENCE / "selecao.json",
                        help="Seleção dos treinos ReLU")
    parser.add_argument("--execucao", choices=[f"{name}/s{seed}" for name in ALTERNATIVES for seed in SEEDS])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sets = [project(*load_partition(args.dados / f"{split}.npz"), "muon_sem_pessoas") for split in ("train", "val")]
    args.saida.mkdir(parents=True, exist_ok=True)
    write_json(args.saida / "proveniencia.json", {
        "plano": read_json(STUDY), "torch": str(torch.__version__),
        "codigo_sha256": {path.name: sha(path) for path in (Path(__file__), CODE / "treino.py", STUDY, PLAN)},
        "dados_sha256": {file: sha(args.dados / file) for file in ("train.npz", "val.npz")},
    })
    if args.execucao:
        activation, seed = args.execucao.split("/")
        run(args.saida, activation, int(seed[1:]), *sets)
        return
    rows = [run(args.saida, activation, seed, *sets) for activation in ALTERNATIVES for seed in SEEDS]
    pd.DataFrame(rows).to_csv(args.saida / "experimentos.csv", index=False)
    base = read_json(args.referencia)["comparacao"]["muon_sem_pessoas"]["por_semente"]
    values = {"relu": base, **{
        name: {str(row["semente"]): row["mae_validacao"] for row in rows if row["ativacao"] == name}
        for name in ALTERNATIVES
    }}
    summary = {}
    for name, scores in values.items():
        if any(score is None for score in scores.values()):
            continue
        gains = {seed: base[seed] - value for seed, value in scores.items()}
        summary[name] = {"media": statistics.mean(scores.values()), "desvio": statistics.stdev(scores.values()),
                         "por_semente": scores, "ganhos_vs_relu": gains, "ganho_medio": statistics.mean(gains.values())}
    write_json(args.saida / "validacao.json", summary)


if __name__ == "__main__":
    main()
