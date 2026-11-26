"""Entrega principal com o mesmo corte de votos em todas as partições."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experimentar import CODE, PLAN, PROTOCOLS, assess_test, choose, load_partition, project
from experimentar import run_one, save_partitions, sha, write_json
from preparar_dados import SOURCE, prepare, read_movies
from treino import MLP

STUDY = CODE / "plano_final_10_votos.json"
RESULTS = CODE.parent / "04_resultados"
OUT = RESULTS / "final_10_votos"
RECIPES = ("muon_sem_pessoas", "muon_com_pessoas")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_filtered(source, destination, plan):
    historical_sources = read_json(RESULTS / "auditoria.json")["sha256_csv"]
    assert {path.name: sha(path) for path in sorted(source.glob("tmdb_movies_*.csv"))} == historical_sources
    movies, audit = read_movies(source, plan)
    for protocol in PROTOCOLS:
        original = pd.read_csv(RESULTS / "dados" / protocol / "particoes.csv").set_index("id")
        kept = original.loc[original["vote_count"].ge(plan["minimo_votos"])]
        assert set(movies["id"]) == set(kept.index)
        aligned = kept.loc[movies["id"]].reset_index(drop=True)
        for name in ("vote_count", "vote_average"):
            assert np.array_equal(movies[name].to_numpy(), aligned[name].to_numpy())
        metadata, features, settings = prepare(movies, aligned["split"])
        target = destination / protocol
        save_partitions(target, metadata, features)
        write_json(target / "preprocessamento.json", settings)
        audit[protocol] = {
            split: {"mantidos": int(kept["split"].eq(split).sum()),
                    "antes": int(original["split"].eq(split).sum())}
            for split in ("train", "val", "test")
        }
    audit["minimo_votos"] = plan["minimo_votos"]
    write_json(destination / "auditoria.json", audit)


def run(protocol, recipe, seed, prepared, output, plan):
    row = run_one(protocol, recipe, seed, prepared, output, plan)
    run_id = row["execucao"]
    row["comando"] = f"python final_10_votos.py --execucao {run_id} --saida reproducoes/final10_{protocol}_{recipe}_s{seed}"
    write_json(output / "logs" / run_id / "resultado.json", row)
    return row


def compare_d3(prepared, output, selected):
    historic = pd.read_csv(RESULTS / "comparacao_d3" / "dados" / "testes_d3.csv")
    partition = prepared / "temporal"
    test, names = load_partition(partition / "test.npz")
    x, y = project(test, names, selected)
    metadata = pd.read_csv(partition / "particoes.csv").query("split == 'test'")
    folder = output / "logs" / "temporal" / selected / "s17"
    config = read_json(folder / "resultado.json")
    model = MLP(config["entradas"])
    model.load_state_dict(torch.load(folder / "modelo.pt", weights_only=True))
    assert np.array_equal(y.numpy(), metadata.vote_average.to_numpy(dtype=np.float32))
    assert np.array_equal(metadata.set_index("id").loc[historic.id, "vote_average"].to_numpy(dtype=np.float32),
                          historic.vote_average.to_numpy(dtype=np.float32))
    with torch.no_grad():
        pred = (model(x) + config["media_treino"]).numpy()
    historic["final_10"] = pd.Series(pred, index=metadata.id).loc[historic.id].to_numpy()
    historic.to_csv(output / "predicoes_pareadas_d3.csv", index=False)
    windows = {"combinado": historic, **{name: group for name, group in historic.groupby("janela")}}
    return {name: {"filmes": len(group),
                   "d3": float((group.prediction_new - group.vote_average).abs().mean()),
                   "final_10": float((group.final_10 - group.vote_average).abs().mean())}
            for name, group in windows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparar", action="store_true")
    parser.add_argument("--somente-aleatorio", action="store_true",
                        help="Reproduz o protocolo principal com os dados preparados do ZIP")
    parser.add_argument("--fonte", type=Path, default=SOURCE)
    parser.add_argument("--dados", type=Path, default=OUT / "dados")
    parser.add_argument("--saida", type=Path, default=OUT)
    parser.add_argument("--execucao")
    args = parser.parse_args()
    study = read_json(STUDY)
    plan = {**read_json(PLAN), "minimo_votos": study["minimo_votos"], "ordem_simplicidade": RECIPES}
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.preparar:
        prepare_filtered(args.fonte, args.dados, plan)
        return
    args.saida.mkdir(parents=True, exist_ok=True)
    write_json(args.saida / "proveniencia.json", {
        "plano": study, "treino": plan, "torch": str(torch.__version__),
        "codigo_sha256": {p.name: sha(p) for p in (CODE / "final_10_votos.py", STUDY, PLAN,
                                                  CODE / "experimentar.py", CODE / "preparar_dados.py", CODE / "treino.py")},
        "dados_sha256": {p.relative_to(args.dados).as_posix(): sha(p) for p in sorted(args.dados.rglob("*"))
                         if p.is_file()},
    })
    if args.execucao:
        protocol, recipe, seed = args.execucao.split("/")
        if protocol not in PROTOCOLS or recipe not in RECIPES or seed not in [f"s{s}" for s in plan["sementes_treino"]]:
            parser.error("Execução inválida")
        run(protocol, recipe, int(seed[1:]), args.dados, args.saida, plan)
        return

    rows = [run("aleatorio", recipe, seed, args.dados, args.saida, plan)
            for recipe in RECIPES for seed in plan["sementes_treino"]]
    assert all(row["situacao"] == "complete" for row in rows)
    selection = choose(rows, plan)
    write_json(args.saida / "selecao.json", selection)
    if args.somente_aleatorio:
        pd.DataFrame(rows).to_csv(args.saida / "experimentos.csv", index=False)
        write_json(args.saida / "teste.json", {
            "aleatorio": assess_test("aleatorio", selection, args.dados, args.saida),
        })
        return
    selected = selection["escolhida"]
    temporal = run("temporal", selected, plan["semente_teste"], args.dados, args.saida, plan)
    assert temporal["situacao"] == "complete"
    pd.DataFrame([*rows, temporal]).to_csv(args.saida / "experimentos.csv", index=False)
    write_json(args.saida / "teste.json", {
        **{protocol: assess_test(protocol, selection, args.dados, args.saida) for protocol in PROTOCOLS},
        "mesmos_filmes_d3": compare_d3(args.dados, args.saida, selected),
    })


if __name__ == "__main__":
    main()
