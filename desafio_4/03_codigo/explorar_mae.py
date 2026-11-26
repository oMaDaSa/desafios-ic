"""Compara dados, arquitetura e perda sob as partições fixas do trabalho final."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import statistics
import sys

import numpy as np
import pandas as pd
import torch

from experimentar import CODE, PLAN, PROTOCOLS, load_partition, sha, write_json
from preparar_dados import PEOPLE_PREFIXES, SOURCE, read_movies
from treino import MLP, evaluate, train

PLAN_MAE = CODE / "plano_mae.json"
RESULTS = CODE.parent / "04_resultados"
OUT = RESULTS / "rodada_mae"
WORD = re.compile(r"[^\W\d_]{3,}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_titles(raw_source, prepared, out):
    hashes = read_json(RESULTS / "auditoria.json")["sha256_csv"]
    observed = {path.name: sha(path) for path in sorted(raw_source.glob("tmdb_movies_*.csv"))}
    if observed != hashes:
        raise ValueError("Os CSVs diferem da coorte preparada")
    movies, _ = read_movies(raw_source, read_json(PLAN), ("original_title",))
    titles = movies.set_index("id")["original_title"].fillna("").map(
        lambda title: frozenset(WORD.findall(title.casefold()))
    )
    out.mkdir(parents=True)
    for protocol in PROTOCOLS:
        meta = pd.read_csv(prepared / protocol / "particoes.csv")
        words = titles.loc[meta["id"]].tolist()
        counts = Counter(word for row, tokens in enumerate(words)
                         if meta["split"].iat[row] == "train" for word in tokens)
        vocabulary = sorted((word for word in counts if counts[word] >= 25),
                            key=lambda word: (-counts[word], word))[:256]
        positions = {word: index for index, word in enumerate(vocabulary)}
        matrix = np.zeros((len(words), len(vocabulary)), dtype=np.uint8)
        for row, tokens in enumerate(words):
            for token in tokens.intersection(positions):
                matrix[row, positions[token]] = 1
        dest = out / protocol
        dest.mkdir()
        write_json(dest / "vocabulario.json", {word: counts[word] for word in vocabulary})
        for split in ("train", "val", "test"):
            np.savez_compressed(dest / f"{split}.npz", id=meta.loc[meta.split.eq(split), "id"],
                                x=matrix[meta.split.eq(split)])


class Dataset:
    def __init__(self, prepared, titles, protocol):
        self.root = prepared / protocol
        self.titles = titles / protocol
        self.meta = pd.read_csv(self.root / "particoes.csv")
        self.cache = {}

    def get(self, split, variant):
        if split not in self.cache:
            (x, y), names = load_partition(self.root / f"{split}.npz")
            meta = self.meta.loc[self.meta["split"].eq(split)]
            assert np.array_equal(y.numpy(), meta["vote_average"].to_numpy(dtype=np.float32))
            self.cache[split] = (x, y, names, meta)
        x, y, names, meta = self.cache[split]
        flags = set(variant.split("+"))
        excluded = () if "pessoas" in flags else PEOPLE_PREFIXES
        if "sem_orcamento" in flags:
            excluded += ("orcamento_",)
        x = x[:, [not name.startswith(excluded) for name in names]]
        if "titulo" in flags:
            with np.load(self.titles / f"{split}.npz", allow_pickle=False) as title_data:
                assert np.array_equal(title_data["id"], meta["id"].to_numpy())
                x = torch.cat((x, torch.from_numpy(title_data["x"]).float()), dim=1)
        if split == "train" and "votos10_treino" in flags:
            mask = torch.tensor(meta["vote_count"].ge(10).to_numpy())
            x, y, meta = x[mask], y[mask], meta.loc[mask.numpy()]
        return (x, y), meta


def settings(variant):
    flags = set(variant.split("+"))
    hidden = (32, 32) if "duas32" in flags else (64, 64, 64) if "tres64" in flags else (32, 32, 32)
    loss = "huber" if "huber" in flags else "mae" if "mae" in flags else "mse"
    return hidden, loss


def errors(model, data, meta, center):
    x, y = data
    with torch.no_grad():
        predictions = model(x) + center
        residuals = predictions - y
    runs = {}
    slices = {
        "todos": np.ones(len(y), dtype=bool),
        "1_a_9": meta["vote_count"].lt(10).to_numpy(),
        "10_mais": meta["vote_count"].ge(10).to_numpy(),
        "2026": meta["release_date"].ge("2026-01-01").to_numpy(),
    }
    for label, values in slices.items():
        if values.any():
            mask = torch.tensor(values)
            chosen = residuals[mask]
            runs[label] = {
                "filmes": int(values.sum()), "mae": chosen.abs().mean().item(),
                "rmse": chosen.square().mean().sqrt().item(),
            }
    return runs


def run(phase, protocol, variant, seed, data, out, plan):
    run_id = f"{phase}/{protocol}/{variant}/s{seed}"
    run_path = out / "logs" / run_id
    result_path = run_path / "resultado.json"
    if result_path.is_file():
        return read_json(result_path)
    train_data, _ = data.get("train", variant)
    val_data, val_meta = data.get("val", variant)
    hidden, loss = settings(variant)
    config = {**read_json(PLAN), "passos": plan[phase]["passos"]}
    model, summary, curves = train(train_data, val_data, "muon", seed, config, hidden=hidden, loss_name=loss)
    result = {
        "execucao": run_id, "fase": phase, "protocolo": protocol, "variante": variant,
        "ocultas": list(hidden), "perda": loss, "n_treino": len(train_data[1]),
        "curvas": f"logs/{run_id}/curvas.csv",
        "comando": f"python explorar_mae.py --execucao {run_id} --saida reproducoes/{run_id.replace('/', '_')}",
        **summary,
    }
    run_path.mkdir(parents=True)
    pd.DataFrame(curves).to_csv(run_path / "curvas.csv", index=False)
    if summary["situacao"] == "complete":
        torch.save(model.state_dict(), run_path / "modelo.pt")
        result["mae_treino"] = evaluate(model, *train_data, summary["media_treino"])["mae"]
        result["validacao"] = errors(model, val_data, val_meta, summary["media_treino"])
        result["mae_val_10_mais"] = result["validacao"]["10_mais"]["mae"]
    write_json(result_path, result)
    print(f"{run_id} MAE={result['mae_validacao']:.6f}" if result["mae_validacao"] is not None else
          f"{run_id} {result['situacao']}", flush=True)
    return result


def averages(rows):
    groups = {}
    for variant in dict.fromkeys(row["variante"] for row in rows):
        entries = [row for row in rows if row["variante"] == variant]
        if any(row["situacao"] != "complete" for row in entries):
            continue
        values = {str(row["semente"]): row["mae_validacao"] for row in entries}
        groups[variant] = {
            "media": statistics.mean(values.values()), "desvio": statistics.stdev(values.values()),
            "sementes": values, "media_10_mais": statistics.mean(row["mae_val_10_mais"] for row in entries),
            "mae_treino": statistics.mean(row["mae_treino"] for row in entries),
            "parametros": entries[0]["parametros"], "entradas": entries[0]["entradas"],
        }
    return groups


def paired(base, candidate):
    return {seed: value - candidate["sementes"][seed] for seed, value in base["sementes"].items()}


def diagnose(data, out):
    summary = {}
    for split in ("train", "val"):
        meta = data.meta.loc[data.meta["split"].eq(split)]
        groups = {
            "todos": meta, "1_a_9": meta.loc[meta["vote_count"].lt(10)],
            "10_mais": meta.loc[meta["vote_count"].ge(10)],
        }
        summary[split] = {
            key: {
                "filmes": len(rows), "media": rows["vote_average"].mean(),
                "desvio": rows["vote_average"].std(),
                "notas_0_ou_10": int(rows["vote_average"].isin([0, 10]).sum()),
                "mediana": rows["vote_average"].median(),
            } for key, rows in groups.items()
        }
    write_json(out / "diagnostico_dados.json", summary)


def explore(prepared, titles, out, plan):
    rows = []
    datasets = {protocol: Dataset(prepared, titles, protocol) for protocol in PROTOCOLS}
    diagnose(datasets["aleatorio"], out)

    def execute(phase, protocol, variants):
        current = [run(phase, protocol, variant, seed, datasets[protocol], out, plan)
                   for variant in dict.fromkeys(variants) for seed in plan[phase]["sementes"]]
        rows.extend(current)
        pd.DataFrame(rows).drop(columns="validacao", errors="ignore").to_csv(out / "experimentos.csv", index=False)
        return current

    screening = averages(execute("triagem", "aleatorio", plan["triagem"]["variantes"]))
    factors = {"huber": "perda", "mae": "perda", "duas32": "arquitetura", "tres64": "arquitetura"}
    selected = {}
    for name in sorted((set(screening) - {"base"}), key=lambda key: (screening[key]["media"], key)):
        selected.setdefault(factors.get(name, name), name)
    candidates = list(selected.values())[:2]
    write_json(out / "triagem.json", {"comparacao": screening, "finalistas": candidates})

    final = execute("confirmacao", "aleatorio", ["base", *candidates, "votos10_treino"])
    comp = averages(final)
    control = comp["base"]
    if len(candidates) == 2 and all(name in comp and comp[name]["media"] < control["media"] for name in candidates):
        final += execute("confirmacao", "aleatorio", ["+".join(candidates)])
        comp = averages(final)
    minimum = plan["confirmacao"]["ganho_minimo"]
    allowed = {
        name: item for name, item in comp.items()
        if control["media"] - item["media"] >= minimum
        and sum(gain > 0 for gain in paired(control, item).values()) >= 2
    }
    if allowed:
        best = min(item["media"] for item in allowed.values())
        chosen = min((name for name in allowed if allowed[name]["media"] <= best + minimum),
                     key=lambda name: (name.count("+"), allowed[name]["media"], name))
    else:
        chosen = "base"

    people = chosen + "+pessoas"
    validation_credits = averages(execute("confirmacao", "aleatorio", [people]))[people]
    temporal = averages(execute("confirmacao", "temporal", ["base", chosen]))
    write_json(out / "selecao.json", {
        "escolhida": chosen, "comparacao": comp,
        "ganho_pareado_vs_base": paired(control, comp[chosen]),
        "com_creditos": validation_credits,
        "ganho_pareado_creditos": paired(comp[chosen], validation_credits),
        "cronologico": temporal,
        "semente_teste": plan["avaliacao"]["semente"],
    })


def assess(prepared, titles, out):
    selection = read_json(out / "selecao.json")
    chosen, seed = selection["escolhida"], selection["semente_teste"]
    findings = {}
    for protocol in PROTOCOLS:
        data = Dataset(prepared, titles, protocol)
        variants = ["base", chosen, "votos10_treino"] if protocol == "aleatorio" else ["base", chosen]
        test = {}
        for variant in dict.fromkeys(variants):
            run_id = f"confirmacao/{protocol}/{variant}/s{seed}"
            run_path = out / "logs" / run_id
            result = read_json(run_path / "resultado.json")
            test_data, meta = data.get("test", variant)
            model = MLP(result["entradas"], result["ocultas"])
            model.load_state_dict(torch.load(run_path / "modelo.pt", weights_only=True))
            model.eval()
            test[variant] = {"execucao": run_id, **errors(model, test_data, meta, result["media_treino"])}
        prior = read_json(RESULTS / "teste.json")[protocol]
        findings[protocol] = {
            "comparacao": test, "mediana_treino_original": prior["mediana_treino"],
            "mae_mediana_original": prior["mae_mediana"], "mae_entrega_anterior": prior["mae"],
        }
    write_json(out / "teste_retrospectivo.json", findings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase", choices=("preparar", "validar", "teste"), default="validar")
    parser.add_argument("--fonte", type=Path, default=SOURCE)
    parser.add_argument("--preparados", type=Path, default=RESULTS / "dados")
    parser.add_argument("--titulos", type=Path, default=OUT / "titulos")
    parser.add_argument("--saida", type=Path, default=OUT)
    parser.add_argument("--execucao", help="ID do índice de experimentos")
    args = parser.parse_args()
    plan = read_json(PLAN_MAE)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.fase == "preparar":
        prepare_titles(args.fonte, args.preparados, args.titulos)
        return
    if args.fase == "teste" and args.execucao is None:
        assess(args.preparados, args.titulos, args.saida)
        return
    provenance = {
        "plano": plan, "python": sys.version.split()[0], "torch": str(torch.__version__),
        "numpy": np.__version__, "pandas": pd.__version__,
        "codigo_sha256": {name: sha(CODE / name) for name in (
            "explorar_mae.py", "treino.py", "preparar_dados.py", "experimentar.py", "plano.json", "plano_mae.json")},
        "dados_sha256": {f"{kind}/{protocol}/{path.name}": sha(path)
                         for kind, folder in (("dados", args.preparados), ("titulos", args.titulos))
                         for protocol in PROTOCOLS for path in sorted((folder / protocol).iterdir()) if path.is_file()},
    }
    args.saida.mkdir(parents=True, exist_ok=True)
    marker = args.saida / "proveniencia.json"
    if marker.exists() and read_json(marker) != provenance:
        parser.error("A saída já contém uma rodada com outra procedência; use uma pasta nova")
    write_json(marker, provenance)
    if args.execucao:
        phase, protocol, variant, seed = args.execucao.split("/")
        if (phase not in ("triagem", "confirmacao") or protocol not in PROTOCOLS
                or not set(variant.split("+")).issubset(set(plan["triagem"]["variantes"]) | {"pessoas"})
                or seed not in [f"s{n}" for n in plan[phase]["sementes"]]):
            parser.error("Identificador de execução inválido")
        run(phase, protocol, variant, int(seed[1:]), Dataset(args.preparados, args.titulos, protocol), args.saida, plan)
        return
    explore(args.preparados, args.titulos, args.saida, plan)


if __name__ == "__main__":
    main()
