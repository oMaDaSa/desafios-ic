"""Compara o D3 e o trabalho final em partições cronológicas idênticas."""
from __future__ import annotations

import argparse
import ast
from pathlib import Path
import statistics

import numpy as np
import pandas as pd
import torch

from experimentar import CODE, PLAN, project, sha, write_json
from explorar_mae import Dataset, OUT, RESULTS, errors, read_json
from preparar_dados import SOURCE, prepare, read_movies
from treino import MLP, train

ORIGINAL = CODE.parents[1] / "desafio_3" / "04_resultados" / "rodada_duracao_completa"
OUTPUT = RESULTS / "comparacao_d3"
STUDY = CODE / "plano_comparar_d3.json"
WINDOWS = ("2023_2025", "2026")
SEEDS = (17, 29, 43)


def historical_features(movies, state):
    """Aplica a codificação publicada do D3, com checagem nos tensores arquivados."""
    year = movies["release_date"].dt.year.to_numpy()
    month = 2 * np.pi * movies["release_date"].dt.month.to_numpy() / 12
    genres = state["genres"]
    found = movies["genre_ids"].map(lambda value: set(ast.literal_eval(value)))
    lang = movies["original_language"]
    known = state["languages_min100_train"]
    runtime = np.log1p(movies["runtime"].to_numpy(dtype=float))
    columns = [
        (year - state["year_mean"]) / state["year_std"], np.sin(month), np.cos(month),
        *(found.map(lambda codes: genre in codes) for genre in genres),
        found.map(lambda codes: not codes), found.map(lambda codes: bool(codes.difference(genres))),
        *(lang.eq(name) for name in known), ~lang.isin(known),
        (runtime - state["runtime_log_mean"]) / state["runtime_log_std"],
    ]
    return np.column_stack(columns).astype(np.float32)


def prepare_comparison(d3, source, destination):
    original = d3 / "protocolo_final" / "dados"
    metadata = pd.read_csv(original / "particoes.csv")
    tests = [pd.read_csv(d3 / "finalista_muon" / f"predicoes_{year}_retrospectivo.csv") for year in WINDOWS]
    ids = pd.concat([metadata["id"], *(part["id"] for part in tests)], ignore_index=True)
    split = pd.concat([metadata["split"], *(part["id"].map(lambda _: "test") for part in tests)], ignore_index=True)
    assert ids.is_unique
    assert {path.name: sha(path) for path in sorted(source.glob("tmdb_movies_*.csv"))} == (
        read_json(RESULTS / "auditoria.json")["sha256_csv"]
    )
    movies, _ = read_movies(source, read_json(PLAN))
    movies = movies.set_index("id").loc[ids].reset_index()
    votes = movies["vote_count"].to_numpy()
    assert np.array_equal(votes[:len(metadata)], metadata["vote_count"].to_numpy())
    assert (votes >= 10).all() and movies["runtime"].gt(0).all()
    d4_meta, d4_features, prep = prepare(movies, split)
    state = read_json(original / "preprocessamento.json")
    d3_features = historical_features(movies, state)
    destination.mkdir(parents=True)
    arrays = {"names_d4": d4_features.columns.to_numpy(dtype=str)}
    with np.load(original / "dataset.npz", allow_pickle=False) as data:
        for kind in ("train", "val"):
            mask = split.eq(kind)
            y = movies.loc[mask, "vote_average"].to_numpy(dtype=np.float32)
            assert np.array_equal(data[f"id_{kind}"], ids[mask].to_numpy())
            assert np.array_equal(data[f"y_{kind}"], y)
            assert np.array_equal(data[f"x_{kind}"], d3_features[mask])
            arrays[f"x3_{kind}"] = data[f"x_{kind}"]
            arrays[f"x4_{kind}"] = d4_features.loc[mask].to_numpy(dtype=np.float32)
            arrays[f"y_{kind}"] = y
            arrays[f"id_{kind}"] = ids[mask].to_numpy()
    np.savez_compressed(destination / "desenvolvimento.npz", **arrays)

    test_frames = []
    for year, original_test in zip(WINDOWS, tests):
        aligned = d4_meta.set_index("id").loc[original_test["id"]]
        assert np.array_equal(aligned.vote_average.to_numpy(dtype=np.float32),
                              original_test.vote_average.to_numpy(dtype=np.float32))
        rows = original_test[["id", "release_date", "vote_average", "prediction_new"]].copy()
        rows["janela"] = year
        test_frames.append(rows)
    pd.concat(test_frames, ignore_index=True).to_csv(destination / "testes_d3.csv", index=False)
    np.savez_compressed(destination / "teste_d4.npz", names=arrays["names_d4"],
                        x=d4_features.loc[split.eq("test")].to_numpy(dtype=np.float32),
                        id=ids[split.eq("test")].to_numpy())
    np.save(destination / "teste_d3.npy", d3_features[split.eq("test")], allow_pickle=False)
    historical = read_json(d3 / "resumo_apresentacao.json")
    checkpoint = d3 / "protocolo_final" / "logs" / historical["test_run_id"] / "modelo.pt"
    write_json(destination / "preparo.json", {
        **prep, "referencia_d3": historical["chosen_finalist"]["values"],
        "mediana_d3": state["train_median"],
        "d3_dataset_sha256": sha(original / "dataset.npz"), "d3_checkpoint_sha256": sha(checkpoint),
    })


def current_predictions(rows):
    data = Dataset(RESULTS / "dados", OUT / "titulos", "temporal")
    output = {}
    for variant in ("muon_sem_pessoas", "muon_com_pessoas"):
        values, meta = data.get("test", "pessoas" if variant.endswith("_com_pessoas") else "base")
        folder = RESULTS / "logs" / "temporal" / variant / "s17"
        config = read_json(folder / "resultado.json")
        model = MLP(config["entradas"])
        model.load_state_dict(torch.load(folder / "modelo.pt", weights_only=True))
        output[variant] = errors(model, values, meta, config["media_treino"])
        with torch.no_grad():
            pred = (model(values[0]) + config["media_treino"]).numpy()
        rows[variant] = pd.Series(pred, index=meta["id"]).loc[rows["id"]].to_numpy()
        assert np.array_equal(meta.set_index("id").loc[rows["id"], "vote_average"].to_numpy(dtype=np.float32),
                              rows["vote_average"].to_numpy(dtype=np.float32))
    return output


def matching_data(prepared, variant):
    with np.load(prepared / "desenvolvimento.npz", allow_pickle=False) as data:
        key = "x3" if variant == "d3_l1" else "x4"
        names = data["names_d4"].tolist()
        parts = [(torch.from_numpy(data[f"{key}_{split}"]), torch.from_numpy(data[f"y_{split}"]))
                 for split in ("train", "val")]
    return parts if key == "x3" else [project(part, names, variant) for part in parts]


def run(prepared, output, variant, seed):
    train_data, val = matching_data(prepared, variant)
    loss = "mae" if variant == "d3_l1" else "mse"
    model, result, curves = train(train_data, val, "muon", seed, read_json(PLAN), loss_name=loss)
    assert result["situacao"] == "complete"
    run_id = f"{variant}/s{seed}"
    folder = output / "logs" / run_id
    folder.mkdir(parents=True)
    report = {"execucao": run_id, "variante": variant, "perda": loss,
              "n_treino": len(train_data[1]), "n_validacao": len(val[1]), **result,
              "comando": f"python comparar_d3.py --execucao {run_id} --saida reproducoes/d3_{variant}_s{seed}"}
    write_json(folder / "resultado.json", report)
    pd.DataFrame(curves).to_csv(folder / "curvas.csv", index=False)
    torch.save(model.state_dict(), folder / "modelo.pt")
    print(f"{run_id} MAE={result['mae_validacao']:.6f}", flush=True)
    return report


def report_comparison(prepared, output, selected):
    rows = pd.read_csv(prepared / "testes_d3.csv").rename(columns={"prediction_new": "d3_mse"})
    temporal = current_predictions(rows)
    names = ["d3_mse", "muon_sem_pessoas", "muon_com_pessoas"]
    if selected != "d3_mse":
        folder = output / "logs" / selected / "s17"
        config = read_json(folder / "resultado.json")
        model = MLP(config["entradas"])
        model.load_state_dict(torch.load(folder / "modelo.pt", weights_only=True))
        y = torch.from_numpy(rows["vote_average"].to_numpy(dtype=np.float32))
        if selected == "d3_l1":
            x = torch.from_numpy(np.load(prepared / "teste_d3.npy", allow_pickle=False))
        else:
            with np.load(prepared / "teste_d4.npz", allow_pickle=False) as data:
                assert np.array_equal(data["id"], rows["id"].to_numpy())
                x, _ = project((torch.from_numpy(data["x"]), y), data["names"].tolist(), selected)
        with torch.no_grad():
            rows[selected] = (model(x) + config["media_treino"]).numpy()
        names.append(selected)
    median = read_json(prepared / "preparo.json")["mediana_d3"]
    rows.to_csv(output / "predicoes_pareadas.csv", index=False)
    windows = {"combinado": rows, **{year: rows.loc[rows["janela"].eq(year)] for year in WINDOWS}}
    write_json(output / "teste_retrospectivo.json", {
        "mesmos_filmes": {year: {
            "filmes": len(part), "mediana_d3": float((part["vote_average"] - median).abs().mean()),
            **{key: float((part[key] - part["vote_average"]).abs().mean()) for key in names},
        } for year, part in windows.items()},
        "teste_d4_completo": temporal,
        "escolhida_na_validacao": selected,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fonte", type=Path, default=SOURCE)
    parser.add_argument("--d3", type=Path, default=ORIGINAL)
    parser.add_argument("--dados", type=Path, default=OUTPUT / "dados")
    parser.add_argument("--saida", type=Path, default=OUTPUT)
    parser.add_argument("--preparar", action="store_true")
    parser.add_argument("--execucao")
    args = parser.parse_args()
    plan = read_json(STUDY)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.preparar:
        prepare_comparison(args.d3, args.fonte, args.dados)
        return
    args.saida.mkdir(parents=True, exist_ok=True)
    write_json(args.saida / "proveniencia.json", {
        "plano": plan, "torch": str(torch.__version__),
        "codigo_sha256": {path.name: sha(path) for path in (
            CODE / "comparar_d3.py", STUDY, PLAN, CODE / "treino.py", CODE / "explorar_mae.py",
            CODE / "experimentar.py", CODE / "preparar_dados.py")},
        "dados_sha256": {path.name: sha(path) for path in sorted(args.dados.iterdir()) if path.is_file()},
    })
    if args.execucao:
        variant, seed = args.execucao.split("/")
        if variant not in plan["variantes"] or seed not in [f"s{value}" for value in SEEDS]:
            parser.error("Execução inválida")
        run(args.dados, args.saida, variant, int(seed[1:]))
        return
    rows = [run(args.dados, args.saida, variant, seed) for variant in plan["variantes"] for seed in SEEDS]
    pd.DataFrame(rows).to_csv(args.saida / "experimentos.csv", index=False)
    reference = read_json(args.dados / "preparo.json")["referencia_d3"]
    values = {"d3_mse": reference, **{
        name: [row["mae_validacao"] for row in rows if row["variante"] == name] for name in plan["variantes"]
    }}
    comp = {name: {
        "media": statistics.mean(group), "desvio": statistics.stdev(group),
        "valores": group, "ganhos": [base - score for base, score in zip(reference, group)],
    } for name, group in values.items()}
    eligible = [name for name in plan["variantes"] if statistics.mean(comp[name]["ganhos"]) >= .005
                and sum(gain > 0 for gain in comp[name]["ganhos"]) >= 2]
    best = min(eligible, key=lambda name: comp[name]["media"], default="d3_mse")
    write_json(args.saida / "selecao.json", {"escolhida": best, "comparacao": comp})
    report_comparison(args.dados, args.saida, best)


if __name__ == "__main__":
    main()
