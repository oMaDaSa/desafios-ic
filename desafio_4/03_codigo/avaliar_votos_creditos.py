"""Compara cortes de votos e indicadores de créditos na mesma validação."""
from argparse import ArgumentParser
from pathlib import Path
import platform
from statistics import mean, median

import numpy as np
import pandas as pd
import torch

from experimentar import CODE, PLAN, load_partition, sha, write_json
from final_10_votos import OUT as FINAL, RESULTS, read_json
from preparar_dados import PEOPLE_PREFIXES
from refinar_mlp import Cohorts, predict
from treino import train

DATA = FINAL / "dados" / "aleatorio"
CUTOFFS = (10, 20, 50, 100)
CREDITS = {"direcao": ("direcao_",), "elenco": ("elenco_",), "direcao_e_elenco": PEOPLE_PREFIXES}


def candidates(cohorts, archived):
    for cutoff in CUTOFFS:
        train_data, _ = cohorts.data("train", cutoff, None)
        val_data, _ = cohorts.data("val", cutoff, None, 10)
        yield str(cutoff), train_data, val_data
    for name, prefixes in CREDITS.items():
        projected = []
        for (x, y), features in archived:
            columns = [not key.startswith(PEOPLE_PREFIXES) or key.startswith(prefixes) for key in features]
            projected.append((x[:, columns], y))
        yield name, *projected


def run(output):
    plan = read_json(PLAN)
    seeds = plan["sementes_treino"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "proveniencia.json", {
        "pergunta": "Aumentar o corte de votos ou incluir nomes de direção e elenco reduz o MAE?",
        "controles": "Mesmo split aleatório, validação fixa 10+, MSE, MLP 32–32–32, Muon + AdamW, 2400 passos e lote 128.",
        "criterio": "Comparar o MAE de todas as variantes nos mesmos filmes de validação. O recorte fixo de 100+ é complementar.",
        "medida_tempo": "Mediana dos tempos do laço de treino em três sementes, incluindo as medições periódicas da validação. Uma thread de CPU. Exclui preparo e escrita dos arquivos.",
        "maquina": platform.platform(), "torch": str(torch.__version__), "threads": torch.get_num_threads(),
        "cortes": CUTOFFS, "creditos": CREDITS, "sementes": seeds,
        "sha256_codigo": {name: sha(CODE / name) for name in (
            Path(__file__).name, "treino.py", "refinar_mlp.py", "preparar_dados.py", "experimentar.py",
        )},
        "sha256_particao": sha(DATA / "particoes.csv"),
    })
    cohorts = Cohorts("aleatorio", False, plan, {})
    cohorts.verify_reference(("train", "val"))
    archived = [load_partition(DATA / f"{split}.npz") for split in ("train", "val")]
    assert archived[0][1] == archived[1][1]
    _, films = cohorts.data("val", 10, None, 10)
    ratings = films.vote_average.to_numpy()
    votes = films.vote_count.to_numpy()
    masks = {cutoff: votes >= cutoff for cutoff in CUTOFFS}
    summary = {}
    experiments = []
    for name, train_data, val_data in candidates(cohorts, archived):
        rows = []
        for seed in seeds:
            model, config, curves = train(train_data, val_data, "muon", seed, plan)
            if config["situacao"] != "complete":
                raise RuntimeError(config["situacao"])
            errors = np.abs(predict(model, val_data[0], config["media_treino"]) - ratings)
            config.update({"variante": name, "filmes_treino": len(train_data[0]),
                           **{f"mae_{cutoff}": float(errors[mask].mean()) for cutoff, mask in masks.items()}})
            folder = output / "logs" / name / f"s{seed}"
            folder.mkdir(parents=True)
            torch.save(model.state_dict(), folder / "modelo.pt")
            pd.DataFrame(curves).to_csv(folder / "curvas.csv", index=False)
            write_json(folder / "resultado.json", config)
            rows.append(config)
            print(f"{name}/s{seed} {config['mae_10']:.5f} {config['tempo_segundos']:.2f}s", flush=True)
        experiments.extend(rows)
        pd.DataFrame(experiments).to_csv(output / "experimentos.csv", index=False)
        summary[name] = {
            **{key: rows[0][key] for key in ("filmes_treino", "entradas", "parametros")},
            "tempo_mediano_s": median(row["tempo_segundos"] for row in rows),
            "validacao": {str(cutoff): {"filmes": int(mask.sum()),
                                        "mae": mean(row[f"mae_{cutoff}"] for row in rows)}
                          for cutoff, mask in masks.items()},
        }
        write_json(output / "validacao.json", summary)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, default=RESULTS / "votos_e_creditos")
    run(parser.parse_args().saida)
