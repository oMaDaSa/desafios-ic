"""Aplica os checkpoints cronológicos congelados às estreias de julho a setembro de 2026."""
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
import torch

from experimentar import PLAN, sha, write_json
from final_10_votos import RESULTS, read_json
from preparar_dados import SOURCE, read_movies
from refinar_mlp import OUT, STUDY, Cohorts, paired_interval, predict, summarize
from treino import MLP

START, END = "2026-07-01", "2026-09-30"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rodada", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.rodada / "janela_jul_set_2026.json"
    if output.exists():
        parser.error("A janela já foi avaliada nesta rodada")
    selection_path = args.rodada / "selecao.json"
    choice = read_json(selection_path)
    study, plan = read_json(STUDY), read_json(PLAN)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cohorts = Cohorts("temporal", False, plan, study)
    old = pd.read_csv(RESULTS / "dados" / "temporal" / "particoes.csv")
    raw, _ = read_movies(SOURCE, {**plan, "data_limite": END, "minimo_votos": 10})
    held_out = raw.loc[raw.release_date.between(START, END) & ~raw.id.isin(old.id)].assign(split="test")
    if held_out.empty or not held_out.id.is_unique:
        raise ValueError("Janela adicional sem IDs únicos elegíveis")
    cohorts.movies = pd.concat([cohorts.movies, held_out], ignore_index=True)
    cohorts.verify_reference(("train", "val"))

    candidate, seed = choice["candidata"], choice["semente_teste"]
    records, predictions, hashes = {}, {}, {}
    for name in ("referencia", candidate):
        folder = args.rodada / "logs" / "checagem" / "temporal" / name / f"s{seed}"
        config = read_json(folder / "resultado.json")
        x, y = cohorts.data("test", 10, config["creditos"], 10)[0]
        checkpoint = folder / "modelo.pt"
        model = MLP(x.shape[1], config["ocultas"])
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
        predictions[name] = predict(model, x, config["media_treino"])
        records[name] = summarize(y.numpy(), predictions[name], config["mediana_treino"])
        hashes[name] = sha(checkpoint)
    held_out[["id", "release_date", "vote_count", "vote_average"]].assign(**predictions).to_csv(
        args.rodada / "predicoes_jul_set_2026.csv", index=False,
    )
    write_json(output, {
        "janela": [START, END], "minimo_votos": 10, "semente": seed,
        "regra": "IDs ausentes de todo o D4 anterior. Sem ajuste adicional. Mesma coleta sem data de snapshot por filme.",
        "sha256_selecao": sha(selection_path), "sha256_checkpoints": hashes, "modelos": records,
        "ganho_pareado": paired_interval(predictions["referencia"], predictions[candidate], y.numpy()),
    })


if __name__ == "__main__":
    main()
