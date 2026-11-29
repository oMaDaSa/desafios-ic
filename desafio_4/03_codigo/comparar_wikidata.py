"""Mede o efeito dos metadados do Wikidata na MLP de 10+ votos."""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baixar_wikidata import PROPERTIES
from experimentar import CODE, PLAN, sha, write_json
from final_10_votos import read_json
from preparar_dados import add_categories
from refinar_mlp import OUT, STUDY, Cohorts, compare, history, paired_interval, predict, run, slices, summarize
from treino import MLP

EXTERNAL_PLAN = CODE / "plano_wikidata.json"
VARIANTS = {"pais": "P495", "diretor_wikidata": "P57", "roteirista_wikidata": "P58"}


class WikidataCohorts(Cohorts):
    def __init__(self, protocol, include_test, movie_plan, study, metadata):
        super().__init__(protocol, include_test, movie_plan, study)
        self.movies = self.movies.join(metadata, on="id")

    @lru_cache(maxsize=8)
    def features(self, minimum, credits):
        if credits not in PROPERTIES:
            return super().features(minimum, credits)
        base = super().features(minimum, None)
        training = self.movies["split"].eq("train") & self.movies["vote_count"].ge(minimum)
        if credits == "P495":
            features = {}
            tokens = self.movies[credits].fillna("").map(lambda value: frozenset(value.split(",")) if value else frozenset())
            add_categories(features, tokens, training, "pais", 100, 24)
            extra = pd.DataFrame(features).to_numpy(dtype=np.float32)
        else:
            rules = self.study["historico"]
            extra = history(self.movies, training, credits, rules["peso_prior"],
                            rules["minimo_votos_filme_anterior"])
        return np.column_stack((base, extra))

    def coverage(self):
        eligible = self.movies.loc[self.movies["vote_count"].ge(10)]
        columns = ["film", *PROPERTIES]
        return {split: {"filmes": len(group), **{name: int(group[name].notna().sum()) for name in columns}}
                for split, group in eligible.groupby("split")}


def load_metadata(snapshot):
    raw = pd.read_csv(snapshot, dtype={"id": "int64", "film": str, "kind": str, "credit": str})
    link_counts = raw.groupby("id")["film"].nunique()
    ambiguous = link_counts.index[link_counts.gt(1)]
    rows = raw.loc[~raw["id"].isin(ambiguous)]
    links = rows[["id", "film"]].drop_duplicates().set_index("id")
    grouped = rows.dropna(subset=["credit"]).groupby(["id", "kind"])["credit"]
    values = grouped.agg(lambda credits: ",".join(sorted(set(credits)))).unstack("kind")
    return links.join(values.reindex(columns=PROPERTIES)), ambiguous.tolist()


def run_external(output, cohorts, movie_plan, phase, variant, seed):
    row = run(output, cohorts, movie_plan, phase, variant, seed)
    row["comando"] = (f"python comparar_wikidata.py --execucao {row['execucao']} "
                      f"--saida reproducoes/wikidata_{phase}_{variant}_s{seed}")
    write_json(output / "logs" / row["execucao"] / "resultado.json", row)
    return row


def reference_rows(reference, phase, protocol, seeds):
    return [read_json(reference / "logs" / phase / protocol / "referencia" / f"s{seed}" / "resultado.json")
            for seed in seeds]


def test(output, reference, movie_plan, study, metadata):
    selection = read_json(output / "selecao.json")
    candidate = selection["candidata"]
    seed = selection["semente_teste"]
    results = {}
    for protocol, phase in (("aleatorio", "confirmacao"), ("temporal", "checagem")):
        cohort = WikidataCohorts(protocol, True, movie_plan, study, metadata)
        cohort.verify_reference(("test",))
        records, predictions = {}, {}
        for variant, logs in (("referencia", reference), (candidate, output)):
            folder = logs / "logs" / phase / protocol / variant / f"s{seed}"
            config = read_json(folder / "resultado.json")
            (x, y), movies = cohort.data("test", 10, config["creditos"], 10)
            model = MLP(x.shape[1], config["ocultas"])
            model.load_state_dict(torch.load(folder / "modelo.pt", weights_only=True))
            pred = predict(model, x, config["media_treino"])
            predictions[variant] = pred
            scores = y.numpy()
            observed = movies[VARIANTS[candidate]].notna().to_numpy()
            by_coverage = {label: summarize(scores[mask], pred[mask], config["mediana_treino"])
                           for label, mask in (("com_campo", observed), ("sem_campo", ~observed)) if mask.any()}
            records[variant] = {"execucao": config["execucao"],
                                "faixas": slices(movies, pred, config["mediana_treino"]), **by_coverage}
        records["ganho_pareado_10+"] = paired_interval(predictions["referencia"], predictions[candidate], scores)
        records["cobertura"] = cohort.coverage()
        columns = ["id", "release_date", "vote_count", "vote_average"]
        movies[columns].assign(campo_disponivel=observed, **predictions).to_csv(
            output / f"predicoes_{protocol}.csv", index=False,
        )
        results[protocol] = records
    write_json(output / "teste_retrospectivo.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", required=True, type=Path)
    parser.add_argument("--referencia", default=OUT, type=Path, help="Campanha completa do refino da MLP")
    parser.add_argument("--coleta", default=OUT / "wikidata" / "creditos_paises.csv.gz", type=Path)
    parser.add_argument("--execucao", help="Reproduz um ID do índice sem abrir o teste")
    parser.add_argument("--teste", action="store_true")
    args = parser.parse_args()
    if args.teste and args.execucao:
        parser.error("Escolha reprodução de um treino ou avaliação")
    study, movie_plan = read_json(STUDY), read_json(PLAN)
    study["variantes"].update({name: {"creditos": prop} for name, prop in VARIANTS.items()})
    source = read_json(args.coleta.with_suffix(".json"))
    if sha(args.coleta) != source["sha256_coleta"]:
        raise ValueError("A coleta Wikidata divergiu da coleta arquivada")
    metadata, ambiguous = load_metadata(args.coleta)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.teste:
        test(args.saida, args.referencia, movie_plan, study, metadata)
        return
    if args.saida.exists():
        parser.error("Use uma pasta de saída nova")
    args.saida.mkdir(parents=True)
    write_json(args.saida / "proveniencia.json", {
        "plano": read_json(EXTERNAL_PLAN), "coleta": source, "associacoes_unicas": len(metadata),
        "ids_ambiguos_excluidos": ambiguous,
        "sha256_codigo": {p.name: sha(p) for p in (
            Path(__file__), EXTERNAL_PLAN, CODE / "baixar_wikidata.py", CODE / "refinar_mlp.py", STUDY,
        )},
        "sha256_proveniencia_referencia": sha(args.referencia / "proveniencia.json"),
    })
    seeds = study["confirmacao"]["sementes"]
    phases = {"confirmacao": "aleatorio", "checagem": "temporal"}
    if args.execucao:
        phase, protocol, variant, seed_label = args.execucao.split("/")
        seed = int(seed_label.removeprefix("s"))
        if phases.get(phase) != protocol or variant not in VARIANTS or seed not in seeds:
            parser.error("Execução inválida")
        cohorts = WikidataCohorts(protocol, False, movie_plan, study, metadata)
        cohorts.verify_reference(("train", "val"))
        run_external(args.saida, cohorts, movie_plan, phase, variant, seed)
        return

    phase = "confirmacao"
    cohort = WikidataCohorts("aleatorio", False, movie_plan, study, metadata)
    cohort.verify_reference(("train", "val"))
    runs = [run_external(args.saida, cohort, movie_plan, phase, variant, seed)
            for variant in VARIANTS for seed in seeds]
    random_result = compare([*reference_rows(args.referencia, phase, cohort.protocol, seeds), *runs])
    candidate = min((name for name in VARIANTS if name in random_result),
                    key=lambda name: random_result[name]["media"])
    random_coverage = cohort.coverage()

    phase = "checagem"
    cohort = WikidataCohorts("temporal", False, movie_plan, study, metadata)
    cohort.verify_reference(("train", "val"))
    temporal_runs = [run_external(args.saida, cohort, movie_plan, phase, candidate, seed) for seed in seeds]
    temporal_result = compare([*reference_rows(args.referencia, phase, cohort.protocol, seeds), *temporal_runs])
    pd.DataFrame([*runs, *temporal_runs]).to_csv(args.saida / "experimentos.csv", index=False)
    write_json(args.saida / "selecao.json", {
        "candidata": candidate, "aleatorio": random_result, "temporal": temporal_result,
        "cobertura_validacao": {"aleatorio": random_coverage, "temporal": cohort.coverage()},
        "semente_teste": 17,
    })


if __name__ == "__main__":
    main()
