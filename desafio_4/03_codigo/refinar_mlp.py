"""Testa arquitetura, perda, créditos e cortes de votos nas partições do D4."""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import groupby
import math
from pathlib import Path
import statistics
import sys

import numpy as np
import pandas as pd
import torch

from experimentar import CODE, PLAN, load_partition, project, sha, write_json
from final_10_votos import OUT as FINAL, RESULTS, read_json
from preparar_dados import PEOPLE_PREFIXES, SOURCE, build_features, parse_names, read_movies
from treino import MLP, train

STUDY = CODE / "plano_refino_mlp.json"
OUT = RESULTS / "refino_mlp"
BANDS = ((1, 3), (4, 5), (6, 9), (10, 49), (50, None))


def history(movies, training, column, prior_weight, minimum_votes):
    """Cada data é transformada antes de alimentar o histórico com o treino do dia."""
    tokens = movies[column].fillna("").map(parse_names)
    previous = defaultdict(lambda: (0, 0.0))
    global_count, global_sum = 0, 0.0
    result = np.zeros((len(movies), 2), dtype=np.float32)
    update = training & movies["vote_count"].ge(minimum_votes)
    ordered = np.argsort(movies["release_date"].to_numpy(), kind="stable")
    dates = movies["release_date"].to_numpy()
    for _, same_day in groupby(ordered, key=dates.__getitem__):
        indices = list(same_day)
        if global_count:
            prior = global_sum / global_count
            for index in indices:
                stats = [previous.get(name, (0, 0.0)) for name in sorted(tokens.iat[index])]
                if stats:
                    result[index] = (
                        statistics.mean((total - count * prior) / (count + prior_weight)
                                        for count, total in stats),
                        math.log1p(max(count for count, _ in stats)),
                    )
        for index in indices:
            if update.iat[index]:
                score = movies["vote_average"].iat[index]
                global_count += 1
                global_sum += score
                for name in tokens.iat[index]:
                    count, total = previous[name]
                    previous[name] = count + 1, total + score
    return result


class Cohorts:
    def __init__(self, protocol, include_test, movie_plan, study):
        paths = sorted(SOURCE.glob("tmdb_movies_*.csv"))
        expected = read_json(RESULTS / "auditoria.json")["sha256_csv"]
        if {path.name: sha(path) for path in paths} != expected:
            raise ValueError("Os CSVs brutos divergiram da coleta arquivada do D4")
        movies, _ = read_movies(SOURCE, movie_plan)
        index = pd.read_csv(RESULTS / "dados" / protocol / "particoes.csv").set_index("id")
        if not index.index.is_unique or set(movies["id"]) != set(index.index):
            raise ValueError("IDs incompatíveis com as partições arquivadas")
        assigned = movies.join(index[["split"]], on="id")
        active = assigned if include_test else assigned.loc[assigned["split"].ne("test")]
        expected_labels = index.loc[active["id"], ["vote_average", "vote_count"]]
        if not np.array_equal(active[["vote_average", "vote_count"]], expected_labels):
            raise ValueError("Notas ou votos divergiram das partições arquivadas")
        self.movies = active.reset_index(drop=True)
        self.protocol = protocol
        self.study = study

    @lru_cache(maxsize=12)
    def features(self, minimum, credits):
        mask = self.movies["split"].eq("train") & self.movies["vote_count"].ge(minimum)
        frame, _, _ = build_features(self.movies, mask)
        included = [not name.startswith(PEOPLE_PREFIXES)
                    or (credits == "diretor_binario" and name.startswith("direcao_"))
                    for name in frame]
        matrix = frame.loc[:, included].to_numpy(dtype=np.float32)
        if credits in ("director", "production_companies"):
            rules = self.study["historico"]
            extra = history(self.movies, mask, credits, rules["peso_prior"],
                            rules["minimo_votos_filme_anterior"])
            matrix = np.column_stack((matrix, extra))
        if not np.isfinite(matrix).all():
            raise ValueError("Há entradas não finitas")
        return matrix

    def data(self, split, minimum, credits, evaluation_minimum=1):
        cutoff = minimum if split == "train" else evaluation_minimum
        mask = self.movies["split"].eq(split) & self.movies["vote_count"].ge(cutoff)
        movies = self.movies.loc[mask]
        x = torch.from_numpy(self.features(minimum, credits)[mask.to_numpy()])
        y = torch.tensor(movies["vote_average"].to_numpy(), dtype=torch.float32)
        return (x, y), movies

    def verify_reference(self, splits):
        folder = FINAL / "dados" / self.protocol
        for split in splits:
            current, movies = self.data(split, 10, None, 10)
            archived, names = load_partition(folder / f"{split}.npz")
            archived_ids = pd.read_csv(folder / "particoes.csv").query("split == @split")["id"]
            exact = all(torch.equal(a, b) for a, b in
                        zip(current, project(archived, names, "muon_sem_pessoas"), strict=True))
            if not exact or not np.array_equal(movies["id"], archived_ids):
                raise ValueError(f"Referência divergente em {self.protocol}/{split}")


def settings(study, variant):
    return {"minimo": 10, "ocultas": [32, 32, 32], "perda": "mse", "creditos": None,
            **study["variantes"][variant]}


def summarize(y, pred, median):
    errors = pred - y
    return {
        "filmes": len(y), "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.square(errors).mean())),
        "mae_mediana": float(np.abs(y - median).mean()),
        "fracao_erro_1_ou_mais": float((np.abs(errors) >= 1).mean()),
        "fracao_notas_6_a_8": float(((y >= 6) & (y <= 8)).mean()),
        "desvio_notas": float(y.std()), "desvio_previsoes": float(pred.std()),
        "p10_p50_p90": np.quantile(y, [0.1, 0.5, 0.9]).tolist(),
        "vies_medio": float(errors.mean()),
    }


def slices(movies, predictions, median):
    y, votes = movies["vote_average"].to_numpy(), movies["vote_count"].to_numpy()
    masks = {f"{cutoff}+": votes >= cutoff for cutoff in (1, 4, 6, 10, 50)}
    for low, high in BANDS:
        if high is not None:
            masks[f"{low}-{high}"] = (votes >= low) & (votes <= high)
    masks["6 a 8"] = (y >= 6) & (y <= 8)
    masks["abaixo de 6"] = y < 6
    masks["acima de 8"] = y > 8
    masks["2026"] = movies["release_date"].dt.year.eq(2026).to_numpy()
    return {name: summarize(y[mask], predictions[mask], median)
            for name, mask in masks.items() if mask.any()}


@torch.no_grad()
def predict(model, x, center):
    model.eval()
    return (model(x) + center).numpy()


def run(output, cohorts, movie_plan, phase, variant, seed):
    protocol, study = cohorts.protocol, cohorts.study
    config = settings(study, variant)
    minimum, credits = config["minimo"], config["creditos"]
    phase_plan = "triagem" if phase == "triagem" else "confirmacao"
    plan = {**movie_plan, "passos": study[phase_plan]["passos"]}
    training, _ = cohorts.data("train", minimum, credits)
    validation, movies = cohorts.data("val", minimum, credits, 10)
    model, result, curves = train(training, validation, "muon", seed, plan,
                                  hidden=config["ocultas"], loss_name=config["perda"])
    run_id = f"{phase}/{protocol}/{variant}/s{seed}"
    folder = output / "logs" / run_id
    folder.mkdir(parents=True, exist_ok=False)
    median = float(np.median(training[1].numpy()))
    result.update({
        "execucao": run_id, "variante": variant, "protocolo": protocol, "fase": phase, **config,
        "filmes_treino": len(training[1]), "mediana_treino": median,
        "comando": f"python refinar_mlp.py --execucao {run_id} --saida reproducoes/{phase}_{protocol}_{variant}_s{seed}",
    })
    pd.DataFrame(curves).to_csv(folder / "curvas.csv", index=False)
    if result["situacao"] == "complete":
        (x, _), movies = cohorts.data("val", minimum, credits)
        diagnostics = slices(movies, predict(model, x, result["media_treino"]), median)
        if abs(diagnostics["10+"]["mae"] - result["mae_validacao"]) > 1e-6:
            raise ValueError("A métrica da validação divergiu da coorte comum")
        write_json(folder / "faixas_validacao.json", diagnostics)
        result["mae_populacao"] = diagnostics[f"{minimum}+"]["mae"]
        result["filmes_populacao_val"] = diagnostics[f"{minimum}+"]["filmes"]
        torch.save(model.state_dict(), folder / "modelo.pt")
    write_json(folder / "resultado.json", result)
    print(f"{run_id}  MAE 10+={result['mae_validacao']}  {result['situacao']}", flush=True)
    return result


def compare(rows):
    summary = {}
    for variant in dict.fromkeys(row["variante"] for row in rows):
        runs = [row for row in rows if row["variante"] == variant]
        if any(row["situacao"] != "complete" for row in runs):
            continue
        values = [row["mae_validacao"] for row in runs]
        summary[variant] = {
            "media": statistics.mean(values), "desvio_amostral": statistics.stdev(values),
            "por_semente": dict(zip((str(row["semente"]) for row in runs), values, strict=True)),
            "mae_populacao": statistics.mean(row["mae_populacao"] for row in runs),
            "parametros": runs[0]["parametros"], "filmes_treino": runs[0]["filmes_treino"],
            "filmes_populacao_val": runs[0]["filmes_populacao_val"],
        }
    reference = summary["referencia"]
    for item in summary.values():
        differences = [reference["por_semente"][seed] - mae for seed, mae in item["por_semente"].items()]
        item["ganho_medio"] = statistics.mean(differences)
        item["sementes_com_ganho"] = sum(value > 0 for value in differences)
    return summary


def campaign(output, movie_plan, study):
    aleatorio = Cohorts("aleatorio", False, movie_plan, study)
    aleatorio.verify_reference(("train", "val"))
    variants = study["variantes"]
    screened = [name for name, config in variants.items() if "minimo" not in config]
    runs = [run(output, aleatorio, movie_plan, "triagem", name, seed)
            for name in screened for seed in study["triagem"]["sementes"]]
    screen = compare(runs)
    next_round = ["referencia", "min4", "min6"]
    families = {config["familia"] for config in variants.values() if "familia" in config}
    for family in sorted(families):
        candidates = [name for name in screen if variants[name].get("familia") == family]
        if candidates:
            next_round.append(min(candidates, key=lambda name: screen[name]["media"]))
    write_json(output / "triagem.json", {"variantes": screen, "confirmar": next_round})
    seeds = study["confirmacao"]["sementes"]
    confirmation = [run(output, aleatorio, movie_plan, "confirmacao", name, seed)
                    for name in next_round for seed in seeds]
    random_result = compare(confirmation)
    threshold = study["confirmacao"]["ganho_minimo"]
    candidates = [name for name in random_result if name != "referencia" and "minimo" not in variants[name]]
    eligible = [name for name in candidates if random_result[name]["ganho_medio"] >= threshold
                and random_result[name]["sementes_com_ganho"] >= 2]
    candidate = min(eligible or candidates, key=lambda name: random_result[name]["media"])
    write_json(output / "confirmacao_aleatoria.json", {"variantes": random_result, "candidata": candidate})

    temporal = Cohorts("temporal", False, movie_plan, study)
    temporal.verify_reference(("train", "val"))
    temporal_runs = [run(output, temporal, movie_plan, "checagem", name, seed)
                     for name in ("referencia", candidate) for seed in seeds]
    temporal_result = compare(temporal_runs)
    chosen = candidate if (candidate in eligible and candidate in temporal_result
                           and temporal_result[candidate]["ganho_medio"] >= -threshold) else "referencia"
    pd.DataFrame([*runs, *confirmation, *temporal_runs]).to_csv(output / "experimentos.csv", index=False)
    write_json(output / "selecao.json", {
        "candidata": candidate, "escolhida": chosen, "elegiveis_aleatorio": eligible,
        "aleatorio": random_result, "temporal": temporal_result, "semente_teste": 17,
    })


def paired_interval(old, new, truth):
    gains = np.abs(old - truth) - np.abs(new - truth)
    rng = np.random.default_rng(2026)
    bootstrap = [float(gains[rng.integers(len(gains), size=len(gains))].mean()) for _ in range(4000)]
    return {"ganho_medio": float(gains.mean()), "ic_95_percentil": np.quantile(bootstrap, [0.025, 0.975]).tolist()}


def assess(output, movie_plan, study):
    selection = read_json(output / "selecao.json")
    seed = selection["semente_teste"]
    report = {}
    for protocol, phase in (("aleatorio", "confirmacao"), ("temporal", "checagem")):
        cohorts = Cohorts(protocol, True, movie_plan, study)
        cohorts.verify_reference(("test",))
        variants = ["referencia", selection["candidata"]]
        if protocol == "aleatorio":
            variants += ["min4", "min6"]
        result, predictions = {}, {}
        for name in variants:
            run_id = f"{phase}/{protocol}/{name}/s{seed}"
            folder = output / "logs" / run_id
            config = read_json(folder / "resultado.json")
            (x, _), movies = cohorts.data("test", config["minimo"], config["creditos"])
            model = MLP(x.shape[1], config["ocultas"])
            model.load_state_dict(torch.load(folder / "modelo.pt", weights_only=True))
            pred = predict(model, x, config["media_treino"])
            predictions[name] = pred
            result[name] = {"execucao": run_id, "faixas": slices(movies, pred, config["mediana_treino"])}
        checked = movies["vote_count"].ge(10).to_numpy()
        if protocol == "aleatorio":
            y = movies["vote_average"].to_numpy()[checked]
            result["ganho_pareado_10+"] = {
                name: paired_interval(predictions["referencia"][checked], predictions[name][checked], y)
                for name in variants[1:]
            }
        movies[["id", "release_date", "vote_count", "vote_average"]].assign(**predictions).to_csv(
            output / f"predicoes_{protocol}.csv", index=False,
        )
        report[protocol] = result
    write_json(output / "teste_retrospectivo.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", required=True, type=Path)
    parser.add_argument("--teste", action="store_true", help="Avalia os checkpoints após gravar a seleção")
    parser.add_argument("--execucao", help="Reproduz um ID do índice sem abrir o teste")
    args = parser.parse_args()
    if args.teste and args.execucao:
        parser.error("Escolha reprodução de um treino ou avaliação")
    movie_plan, study = read_json(PLAN), read_json(STUDY)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.teste:
        assess(args.saida, movie_plan, study)
        return
    if args.saida.exists():
        parser.error("Use uma pasta de saída nova para o treino")
    args.saida.mkdir(parents=True)
    write_json(args.saida / "proveniencia.json", {
        "plano": study, "treino": movie_plan, "python": sys.version.split()[0],
        "torch": str(torch.__version__), "numpy": np.__version__, "pandas": pd.__version__,
        "sha256_codigo": {name: sha(CODE / name) for name in (
            "refinar_mlp.py", STUDY.name, PLAN.name, "experimentar.py", "treino.py",
            "preparar_dados.py", "final_10_votos.py",
        )},
        "sha256_base": sha(RESULTS / "auditoria.json"),
        "sha256_particoes": {name: sha(RESULTS / "dados" / name / "particoes.csv")
                             for name in ("aleatorio", "temporal")},
    })
    if args.execucao:
        phase, protocol, variant, seed_label = args.execucao.split("/")
        seed = int(seed_label.removeprefix("s"))
        allowed = {"triagem": "aleatorio", "confirmacao": "aleatorio", "checagem": "temporal"}
        if allowed.get(phase) != protocol or variant not in study["variantes"]:
            parser.error("Execução inválida")
        cohorts = Cohorts(protocol, False, movie_plan, study)
        cohorts.verify_reference(("train", "val"))
        run(args.saida, cohorts, movie_plan, phase, variant, seed)
        return
    campaign(args.saida, movie_plan, study)


if __name__ == "__main__":
    main()
