"""Compara embeddings, combinações de históricos e uma MLP de distribuição de notas."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import math
from pathlib import Path
import statistics
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from comparar_wikidata import load_metadata
from experimentar import CODE, PLAN, load_partition, project, sha, write_json
from final_10_votos import RESULTS, read_json
from preparar_dados import parse_names
from refinar_mlp import OUT as REFINEMENT, STUDY, Cohorts, history, paired_interval, slices
from treino import CLIP_NORM, MLP, RECIPES, make_optimizers, rate_factor, train

PLAN_CREDITS = CODE / "plano_creditos_aprendidos.json"
OUT = RESULTS / "creditos_aprendidos"
WIKIDATA = REFINEMENT / "wikidata" / "creditos_paises.csv.gz"


class Dataset:
    def __init__(self, protocol, cutoff, movie_plan, specs, include_test=False):
        self.cohorts = Cohorts(protocol, include_test, movie_plan, read_json(STUDY))
        self.movies = self.cohorts.movies
        self.cutoff = cutoff
        self.specs = specs
        self.training = self.movies["split"].eq("train") & self.movies["vote_count"].ge(cutoff)
        splits = ("train", "val", "test") if include_test else ("train", "val")
        if cutoff == 10:
            self.cohorts.verify_reference(splits)
        else:
            for split in splits:
                data, _ = self.cohorts.data(split, cutoff, None, cutoff)
                original, names = load_partition(RESULTS / "dados" / protocol / f"{split}.npz")
                old = project(original, names, "muon_sem_pessoas")
                if not all(torch.equal(a, b) for a, b in zip(data, old, strict=True)):
                    raise ValueError(f"As entradas de {split} diferem da referência ampla")

    @lru_cache(maxsize=6)
    def historical(self, column):
        if column == "P58":
            wiki, _ = load_metadata(WIKIDATA)
            frame = self.movies.join(wiki[[column]], on="id")
        else:
            frame = self.movies
        rules = self.cohorts.study["historico"]
        return history(frame, self.training, column, rules["peso_prior"], rules["minimo_votos_filme_anterior"])

    @lru_cache(maxsize=2)
    def director_ids(self):
        tokens = self.movies["director"].fillna("").map(parse_names)
        counts = Counter(name for names in tokens.loc[self.training] for name in names)
        minimum = self.specs["embedding"]["minimo_filmes_no_treino"]
        names = sorted(name for name, count in counts.items() if count >= minimum)
        vocab = {name: index for index, name in enumerate(names, 1)}
        encoded = [sorted(vocab[name] for name in names if name in vocab) for names in tokens]
        width = max(1, max(map(len, encoded)))
        ids = torch.zeros((len(encoded), width), dtype=torch.long)
        for index, row in enumerate(encoded):
            ids[index, :len(row)] = torch.tensor(row, dtype=torch.long)
        return ids, counts, vocab

    def inputs(self, split, config):
        (x, y), films = self.cohorts.data(split, self.cutoff, None, self.cutoff)
        features = [torch.from_numpy(self.historical(name)[films.index]) for name in config["historicos"]]
        return (torch.cat([x, *features], dim=1) if features else x, y), films

    def ids_for(self, films):
        return self.director_ids()[0][films.index.to_numpy(copy=True)]

    def coverage(self, split):
        _, counts, vocab = self.director_ids()
        selected = self.movies.loc[self.movies["split"].eq(split) & self.movies["vote_count"].ge(self.cutoff)]
        available = selected["director"].fillna("").map(parse_names)
        status = available.map(
            lambda names: "treinavel" if names & vocab.keys() else "raro" if names & counts.keys()
            else "inedito" if names else "ausente"
        )
        return status.value_counts().to_dict()


class EmbeddingMLP(nn.Module):
    def __init__(self, inputs, vocab_size, width):
        super().__init__()
        self.backbone = MLP(inputs + width)
        self.embedding = nn.Embedding(vocab_size + 1, width, padding_idx=0)
        with torch.no_grad():
            nn.init.normal_(self.embedding.weight[1:], std=0.02)

    def forward(self, x, ids):
        count = ids.ne(0).sum(dim=1, keepdim=True).clamp_min(1)
        pooled = self.embedding(ids).sum(dim=1) / count
        return self.backbone(torch.cat((x, pooled), dim=1))


class ScoreDistribution(MLP):
    def __init__(self, inputs, centers):
        super().__init__(inputs)
        self.head = nn.Linear(self.head.in_features, centers)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)


def distribution_loss(logits, scaled_scores):
    left = scaled_scores.floor().long()
    right = (left + 1).clamp_max(logits.shape[1] - 1)
    fraction = scaled_scores - left
    log_prob = logits.log_softmax(dim=1)
    at = torch.arange(len(left))
    return -((1 - fraction) * log_prob[at, left] + fraction * log_prob[at, right]).mean()


def distribution_median(logits, spacing):
    probabilities = logits.softmax(dim=1)
    cdf = probabilities.cumsum(dim=1)
    index = (cdf < 0.5).sum(dim=1).clamp_max(logits.shape[1] - 1)
    at = torch.arange(len(index))
    mass = probabilities[at, index]
    before = cdf[at, index] - mass
    fraction = ((0.5 - before) / mass.clamp_min(1e-12)).clamp(0, 1)
    center = index * spacing
    low = (center - spacing / 2).clamp_min(0)
    high = (center + spacing / 2).clamp_max(10)
    return low + fraction * (high - low)


def network(inputs, dataset, config):
    if config.get("embedding"):
        vocab = dataset.director_ids()[2]
        return EmbeddingMLP(inputs, len(vocab), dataset.specs["embedding"]["dimensoes"])
    if config.get("distribuicao"):
        return ScoreDistribution(inputs, dataset.specs["distribuicao"]["centros"])
    return MLP(inputs)


@torch.no_grad()
def inference(model, x, films, dataset, center):
    if isinstance(model, ScoreDistribution):
        return distribution_median(model(x), dataset.specs["distribuicao"]["intervalo"])
    if isinstance(model, EmbeddingMLP):
        return model(x, dataset.ids_for(films)) + center
    return model(x) + center


def fit_special(dataset, training, validation, train_films, val_films, config, seed, plan):
    """Mantém a ordem de lotes e o agendamento usados em treino.py."""
    x, y = training
    xv, yv = validation
    embedding = config.get("embedding", False)
    ordinal = config.get("distribuicao", False)
    torch.manual_seed(seed)
    model = network(x.shape[1], dataset, config)
    center = float(y.double().mean())
    recipe = RECIPES["muon"]
    base = model.backbone if embedding else model
    optimizers, rates = make_optimizers(base, "muon", recipe["lr"], recipe["aux_lr"])
    if embedding:
        rate = dataset.specs["embedding"]["taxa_adamw"]
        optimizers.append(torch.optim.AdamW(model.embedding.parameters(), lr=rate, weight_decay=0.01))
        rates.append(rate)
    ids = dataset.ids_for(train_films) if embedding else None
    spacing = dataset.specs["distribuicao"]["intervalo"]
    target = y / spacing if ordinal else y - center
    generator = torch.Generator().manual_seed(seed + 10000)
    steps, batch_size = plan["passos"], plan["lote"]
    passes = math.ceil(steps * batch_size / len(x))
    order = torch.cat([torch.randperm(len(x), generator=generator) for _ in range(passes)])
    rows = []
    started = time.perf_counter()
    for step in range(1, steps + 1):
        factor = rate_factor(step, steps, recipe["schedule"])
        for optimizer, rate in zip(optimizers, rates, strict=True):
            optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups:
                group["lr"] = factor * rate
        batch = order[(step - 1) * batch_size:step * batch_size]
        logits = model(x[batch], ids[batch]) if embedding else model(x[batch])
        loss = distribution_loss(logits, target[batch]) if ordinal else (logits - target[batch]).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Perda inválida no passo {step}")
        loss.backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM, error_if_nonfinite=True)
        for optimizer in optimizers:
            optimizer.step()
        if step == 1 or step % plan["log_cada"] == 0 or step == steps:
            pred = inference(model, xv, val_films, dataset, center)
            err = pred - yv
            rows.append({"step": step, "train_batch_loss": loss.item(), "grad_global": grad.item(),
                         "val_mae": err.abs().mean().item(), "val_mse": err.square().mean().item()})
    return model, {
        "situacao": "complete", "passos_concluidos": steps, "passos_previstos": steps, "lote": batch_size,
        "tempo_segundos": time.perf_counter() - started, "media_treino": center, "entradas": x.shape[1],
        "parametros": sum(p.numel() for p in model.parameters()), "mae_validacao": rows[-1]["val_mae"],
        "mse_validacao": rows[-1]["val_mse"],
    }, rows


def run(out, group, protocol, dataset, recipe, seed, movie_plan):
    config = dataset.specs[group][recipe]
    training, train_films = dataset.inputs("train", config)
    validation, val_films = dataset.inputs("val", config)
    run_id = f"{protocol}/{recipe}/s{seed}"
    folder = out / "logs" / run_id
    folder.mkdir(parents=True, exist_ok=False)
    if config.get("embedding") or config.get("distribuicao"):
        model, scores, curves = fit_special(dataset, training, validation, train_films, val_films,
                                            config, seed, movie_plan)
    else:
        model, scores, curves = train(training, validation, "muon", seed, movie_plan)
    result = {"execucao": run_id, "protocolo": protocol, "variante": recipe, "semente": seed, **scores,
              "configuracao": config, "mediana_treino": float(np.median(training[1].numpy())),
              "comando": f"python aprender_creditos.py --grupo {group} --execucao {run_id} --saida reproducoes/{group}_{recipe}_s{seed}"}
    pd.DataFrame(curves).to_csv(folder / "curvas.csv", index=False)
    write_json(folder / "resultado.json", result)
    if scores["situacao"] != "complete":
        raise RuntimeError(scores["situacao"])
    torch.save(model.state_dict(), folder / "modelo.pt")
    pred = inference(model, validation[0], val_films, dataset, scores["media_treino"]).numpy()
    diagnostics = slices(val_films, pred, result["mediana_treino"])
    if abs(diagnostics[f"{dataset.cutoff}+"]["mae"] - scores["mae_validacao"]) > 1e-6:
        raise ValueError("A métrica de validação divergiu da população do treino")
    write_json(folder / "faixas_validacao.json", diagnostics)
    print(f"{group}/{run_id}: MAE {scores['mae_validacao']:.6f}", flush=True)
    return result


def reference(group, protocol, seed):
    if group == "amplo":
        return RESULTS / "rodada_mae" / "logs" / "confirmacao" / "aleatorio" / "base" / f"s{seed}"
    phase = "confirmacao" if protocol == "aleatorio" else "checagem"
    return REFINEMENT / "logs" / phase / protocol / "historico_diretor" / f"s{seed}"


def compare(rows, group, protocol, seeds):
    baseline = {str(seed): read_json(reference(group, protocol, seed) / "resultado.json")["mae_validacao"]
                for seed in seeds}
    result = {"referencia": {"media": statistics.mean(baseline.values()), "por_semente": baseline}}
    for recipe in dict.fromkeys(row["variante"] for row in rows):
        items = [row for row in rows if row["variante"] == recipe]
        values = {str(row["semente"]): row["mae_validacao"] for row in items}
        gains = [baseline[seed] - mae for seed, mae in values.items()]
        result[recipe] = {"media": statistics.mean(values.values()), "por_semente": values,
                          "ganho_medio": statistics.mean(gains), "sementes_com_ganho": sum(g > 0 for g in gains),
                          "parametros": items[0]["parametros"]}
    return result


def assess(out, group, dataset):
    choice = read_json(out / "selecao.json")
    seed, candidate = choice["semente_teste"], choice["candidata"]
    base = {"historicos": [] if group == "amplo" else ["director"]}
    items = (
        ("referencia", base, reference(group, "aleatorio", seed)),
        (candidate, dataset.specs[group][candidate], out / "logs" / "aleatorio" / candidate / f"s{seed}"),
    )
    predictions, test = {}, {}
    for name, config, folder in items:
        (x, y), films = dataset.inputs("test", config)
        model = network(x.shape[1], dataset, config)
        model.load_state_dict(torch.load(folder / "modelo.pt", weights_only=True))
        run = read_json(folder / "resultado.json")
        pred = inference(model, x, films, dataset, run["media_treino"]).numpy()
        median = float(np.median(dataset.inputs("train", config)[0][1].numpy()))
        predictions[name] = pred
        test[name] = slices(films, pred, median)
    truth = films["vote_average"].to_numpy()
    test["ganho_pareado"] = paired_interval(predictions["referencia"], predictions[candidate], truth)
    films[["id", "release_date", "vote_count", "vote_average"]].assign(**predictions).to_csv(
        out / "predicoes_teste.csv", index=False,
    )
    write_json(out / "teste_retrospectivo.json", test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grupo", choices=("principal", "amplo"), required=True)
    parser.add_argument("--saida", type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--teste", action="store_true")
    action.add_argument("--execucao")
    args = parser.parse_args()
    cutoff = 10 if args.grupo == "principal" else 1
    specs, plan = read_json(PLAN_CREDITS), read_json(PLAN)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = args.saida
    if args.teste:
        assess(out, args.grupo, Dataset("aleatorio", cutoff, plan, specs, True))
        return
    protocol = "aleatorio"
    if args.execucao:
        protocol, recipe, label = args.execucao.split("/")
        if (protocol not in ("aleatorio", "temporal") or recipe not in specs[args.grupo]
                or label not in {f"s{seed}" for seed in specs["sementes"]}
                or (args.grupo == "amplo" and protocol == "temporal")):
            parser.error("Execução inválida")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "proveniencia.json", {
        "plano": specs, "treino": plan, "torch": str(torch.__version__),
        "sha256_coleta_wikidata": sha(WIKIDATA),
        "sha256_codigo": {name: sha(CODE / name) for name in (
            Path(__file__).name, PLAN_CREDITS.name, PLAN.name, STUDY.name,
            "treino.py", "refinar_mlp.py", "preparar_dados.py", "comparar_wikidata.py", "experimentar.py",
        )},
        "sha256_particoes": {p: sha(RESULTS / "dados" / p / "particoes.csv") for p in ("aleatorio", "temporal")},
    })
    data = Dataset(protocol, cutoff, plan, specs)
    if args.execucao:
        run(out, args.grupo, protocol, data, recipe, int(label[1:]), plan)
        return
    seeds = specs["sementes"]
    rows = [run(out, args.grupo, "aleatorio", data, name, seed, plan)
            for name in specs[args.grupo] for seed in seeds]
    random_result = compare(rows, args.grupo, "aleatorio", seeds)
    candidate = min(specs[args.grupo], key=lambda name: random_result[name]["media"])
    result = {"candidata": candidate, "semente_teste": 17, "aleatorio": random_result}
    if args.grupo == "principal":
        temporal = Dataset("temporal", cutoff, plan, specs)
        temporal_rows = [run(out, args.grupo, "temporal", temporal, candidate, seed, plan) for seed in seeds]
        rows.extend(temporal_rows)
        result["temporal"] = compare(temporal_rows, args.grupo, "temporal", seeds)
        result["cobertura_embedding"] = {p: {split: d.coverage(split) for split in ("train", "val")}
                                        for p, d in (("aleatorio", data), ("temporal", temporal))}
        threshold = specs["ganho_minimo"]
        promoted = (random_result[candidate]["ganho_medio"] >= threshold
                    and random_result[candidate]["sementes_com_ganho"] >= 2
                    and result["temporal"][candidate]["ganho_medio"] >= -threshold)
        result["escolhida"] = candidate if promoted else "referencia"
    pd.DataFrame(rows).to_csv(out / "experimentos.csv", index=False)
    write_json(out / "selecao.json", result)


if __name__ == "__main__":
    main()
