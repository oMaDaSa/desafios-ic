"""Experimento exploratorio isolado: dados completos, orcamento em dolares de 2000.

Execute na raiz de desafio_3: python 03_codigo/estudo_orcamento.py
Usa somente treino (ate 2020) e validacao (2021-2022). Nao consulta testes.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from melhorar_dados import development_frame, names
from treino import Config, load_data, sha, train, write_json

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "04_resultados" / "estudo_orcamento_2000"
CPI_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNS"
CPI_FILE = OUT / "cpi_u_mensal_fred.csv"
SEEDS = (17, 29, 43)
CONFIG = Config(optimizer="adamw", lr=0.01, schedule="warmup_cosine", steps=2400,
                batch_size=128, log_every=20)
CASES = (
    ("base_idiomas100", "core", 100, "none", False),
    ("base_idiomas300", "core", 300, "none", False),
    ("orcamento_nominal", "core", 100, "nominal", False),
    ("orcamento_2000", "core", 100, "cpi2000", False),
    ("orcamento_2000_idiomas300", "core", 300, "cpi2000", False),
    ("estudio_controle", "studio", 300, "cpi2000", False),
    ("estudio_incluido", "studio", 300, "cpi2000", True),
)


def annual_cpi():
    OUT.mkdir(parents=True, exist_ok=True)
    if not CPI_FILE.exists():
        response = requests.get(CPI_URL, timeout=40)
        response.raise_for_status()
        if not response.text.startswith("observation_date,CPIAUCNS\n"):
            raise ValueError("Resposta CPI inesperada; nenhum treino sera iniciado")
        CPI_FILE.write_bytes(response.content)
    monthly = pd.read_csv(CPI_FILE)
    monthly["year"] = pd.to_datetime(monthly.observation_date).dt.year
    annual = monthly.groupby("year").CPIAUCNS.mean()
    annual = annual.loc[1920:2022]
    assert annual.notna().all() and len(annual) == 103
    assert abs(annual.loc[2000] - 172.2) < 1e-8
    return annual


def eligible(frame):
    # Apenas campos usados por uma das receitas. 0 em budget/runtime = ausente.
    checks = {
        "runtime": pd.to_numeric(frame.runtime, errors="coerce").gt(0),
        "budget": pd.to_numeric(frame.budget, errors="coerce").gt(0),
        "genre_ids": frame.genre_ids.map(lambda value: bool(ast.literal_eval(value)) if isinstance(value, str) else False),
        "original_language": frame.original_language.notna() & frame.original_language.astype(str).str.strip().ne(""),
        "production_companies": frame.production_companies.map(lambda value: bool(names(value))),
    }
    core = checks["runtime"] & checks["budget"] & checks["genre_ids"] & checks["original_language"]
    studio = core & checks["production_companies"]
    groups = {"core": frame.loc[core].copy(), "studio": frame.loc[studio].copy()}
    report = {}
    for split in ("train", "val"):
        subset = frame.loc[frame.split.eq(split)]
        report[split] = {"original": int(len(subset)),
                         "valid_fields": {name: int(mask.loc[subset.index].sum()) for name, mask in checks.items()},
                         "core": int(groups["core"].split.eq(split).sum()),
                         "studio": int(groups["studio"].split.eq(split).sum())}
    for label, subset in groups.items():
        assert subset.id.is_unique and subset.split.value_counts().min() >= 300
        assert (subset.vote_count >= 10).all()
    return groups, report


def fit(frame, language_min, budget_mode, studio, annual):
    tr = frame.loc[frame.split.eq("train")]
    genre = sorted({int(g) for value in tr.genre_ids for g in ast.literal_eval(value)})
    lang_counts = tr.original_language.value_counts()
    languages = sorted(lang_counts[lang_counts >= language_min].index.tolist())
    if not languages:
        raise ValueError("Nenhum idioma atingiu o limiar")
    year = tr.date.dt.year.to_numpy(dtype=float)
    runtime = np.log1p(tr.runtime.to_numpy(dtype=float))
    state = {"genres": genre, "languages": languages, "language_min_train": language_min,
             "year_mean": float(year.mean()), "year_std": float(year.std()),
             "runtime_log_mean": float(runtime.mean()), "runtime_log_std": float(runtime.std()),
             "target_mean": float(tr.vote_average.mean()),
             "train_median": float(tr.vote_average.median()),
             "budget_mode": budget_mode, "budget_base_year": 2000 if budget_mode == "cpi2000" else None,
             "budget_log_mean": None, "budget_log_std": None, "studios": [],
             "fit_split": "train", "required_complete_fields": ["release_date", "genre_ids", "original_language", "runtime", "budget"] + (["production_companies"] if studio else []),
             "cpi_file_sha256": sha(CPI_FILE), "preparation_source_sha256": sha(__file__)}
    if budget_mode != "none":
        budget = tr.budget.to_numpy(dtype=float)
        if budget_mode == "cpi2000":
            budget = budget * annual.loc[2000] / tr.date.dt.year.map(annual).to_numpy(dtype=float)
        budget = np.log1p(budget)
        state["budget_log_mean"] = float(budget.mean())
        state["budget_log_std"] = float(budget.std())
    if studio:
        count = Counter(n for value in tr.production_companies for n in names(value))
        state["studios"] = [name for name, freq in sorted(count.items(), key=lambda item: (-item[1], item[0]))
                            if freq >= 20][:64]
    assert state["year_std"] > 0 and state["runtime_log_std"] > 0
    assert budget_mode == "none" or state["budget_log_std"] > 0
    return state


def transform(frame, state, annual):
    genre = frame.genre_ids.map(lambda value: set(ast.literal_eval(value)))
    month = frame.date.dt.month.to_numpy()
    year = frame.date.dt.year.to_numpy(dtype=float)
    columns = [(year-state["year_mean"])/state["year_std"],
               np.sin(2*np.pi*month/12), np.cos(2*np.pi*month/12)]
    names_out = ["year_z", "month_sin", "month_cos"]
    for item in state["genres"]:
        columns.append(np.array([float(item in values) for values in genre]))
        names_out.append(f"genre_{item}")
    columns += [np.zeros(len(frame)), np.array([float(any(item not in state["genres"] for item in values)) for values in genre])]
    names_out += ["genre_missing", "genre_unknown"]
    for item in state["languages"]:
        columns.append(frame.original_language.eq(item).to_numpy(dtype=float))
        names_out.append(f"lang_{item}")
    columns.append((~frame.original_language.isin(state["languages"])).to_numpy(dtype=float))
    names_out.append("lang_other")
    runtime = np.log1p(frame.runtime.to_numpy(dtype=float))
    columns.append((runtime-state["runtime_log_mean"])/state["runtime_log_std"])
    names_out.append("runtime_log_z")
    if state["budget_mode"] != "none":
        budget = frame.budget.to_numpy(dtype=float)
        if state["budget_mode"] == "cpi2000":
            budget = budget * annual.loc[2000] / frame.date.dt.year.map(annual).to_numpy(dtype=float)
        columns.append((np.log1p(budget)-state["budget_log_mean"])/state["budget_log_std"])
        names_out.append("budget_log_z")
    if state["studios"]:
        studio_sets = frame.production_companies.map(lambda value: set(names(value)))
        vocab = set(state["studios"])
        for item in state["studios"]:
            columns.append(np.array([float(item in values) for values in studio_sets]))
            names_out.append(f"studio::{item}")
        columns.append(np.array([float(any(item not in vocab for item in values)) for values in studio_sets]))
        names_out.append("studio_other")
    result = np.column_stack(columns).astype("float32")
    assert result.shape == (len(frame), len(names_out)) and np.isfinite(result).all()
    return result, names_out


def prepare(case, groups, annual, raw_sha):
    name, cohort, language_min, budget_mode, studio = case
    folder = OUT / "variantes" / name
    dest = folder / "dados"
    dest.mkdir(parents=True, exist_ok=True)
    frame = groups[cohort]
    state = fit(frame, language_min, budget_mode, studio, annual)
    arrays = {}
    feature_names = None
    counts = {}
    for split in ("train", "val"):
        part = frame.loc[frame.split.eq(split)]
        matrix, names_out = transform(part, state, annual)
        assert feature_names is None or names_out == feature_names
        feature_names = names_out
        arrays[f"x_{split}"] = matrix
        arrays[f"y_{split}"] = part.vote_average.to_numpy(dtype="float32")
        arrays[f"id_{split}"] = part.id.to_numpy(dtype="int64")
        counts[split] = int(len(part))
    np.savez_compressed(dest / "dataset.npz", **arrays)
    state["dataset_npz_sha256"] = sha(dest / "dataset.npz")
    state["feature_names"] = feature_names
    write_json(dest / "preprocessamento.json", state)
    write_json(dest / "auditoria.json", {"data_sha256": raw_sha, "n_features": len(feature_names),
                                       "cohort": cohort, "splits": {key: {"n": value} for key, value in counts.items()},
                                       "test_not_loaded": True, "complete_cases_only": True})
    frame[["id", "title", "release_date", "split", "budget", "runtime", "original_language"]].to_csv(dest / "particoes.csv", index=False)
    return folder, state, counts


def main():
    annual = annual_cpi()
    frame = development_frame()
    groups, coverage = eligible(frame)
    raw_sha = json.loads((ROOT / "04_resultados/rodada_inicial/dados/auditoria.json").read_text(encoding="utf-8"))["data_sha256"]
    plan = {"question": "Orcamento corrigido pela inflacao, idiomas agrupados e estudios ajudam nos mesmos filmes com campos completos?",
            "date_window": {"train": "1920-2020", "val": "2021-2022"},
            "target": "vote_average", "metric": "MAE da validacao no ultimo passo, menor e melhor",
            "test_policy": "Nenhum teste de 2023-2025 ou 2026 sera consultado; ambos ja expostos em campanhas anteriores",
            "selection": "Comparacoes pareadas por semente em coortes identicas; ganho deve superar o desvio das diferencas e ter sinal positivo nas tres sementes para ser chamado consistente",
            "model_recipe": asdict(CONFIG), "seeds": SEEDS, "cases": CASES,
            "budget_rule": "Apenas positivo; ajustar a dolares de 2000 via CPI-U anual pela data de estreia, depois log1p e padronizar com treino",
            "studio_rule": "Exigir pelo menos um estudio para coorte studio; vocabulario no treino, minimo 20 aparicoes, maximo 64",
            "cpi_source": CPI_URL, "cpi_reference": "https://www.bls.gov/cpi/factsheets/purchasing-power-constant-dollars.htm",
            "cpi_file_sha256": sha(CPI_FILE), "cpi_2000": float(annual.loc[2000]),
            "source_code_sha256": sha(__file__), "raw_data_sha256": raw_sha,
            "currency_assumption": "Valores do TMDB tratados como USD; moeda de cada registro nao foi verificada",
            "time_assumption": "Ano de estreia aproxima ano do gasto; CPI anual pode nao estar disponivel antes da estreia",
            "coverage": coverage}
    plan_file = OUT / "plano.json"
    if plan_file.exists():
        assert json.loads(plan_file.read_text(encoding="utf-8")) == plan, "Plano salvo mudou"
    else:
        write_json(plan_file, plan)
    rows = []
    for case in CASES:
        name, cohort, language_min, budget_mode, studio = case
        folder, state, counts = prepare(case, groups, annual, raw_sha)
        dataset = load_data(folder)
        for seed in SEEDS:
            run_id = f"{name}_s{seed}"
            result_file = folder / "logs" / run_id / "resultado.json"
            if result_file.exists():
                result = json.loads(result_file.read_text(encoding="utf-8"))
                assert result["config"] == asdict(Config(**{**asdict(CONFIG), "seed": seed}))
                assert json.loads((folder / "logs" / run_id / "config.json").read_text(encoding="utf-8"))["dataset_npz_sha256"] == state["dataset_npz_sha256"]
            else:
                result = train(Config(**{**asdict(CONFIG), "seed": seed}), run_id, "exploratorio_orcamento",
                               f"coorte={cohort}; budget={budget_mode}; idioma_min={language_min}; estudios={studio}", folder, dataset)
            row = {"case": name, "cohort": cohort, "seed": seed, "language_min": language_min,
                   "languages": len(state["languages"]), "budget_mode": budget_mode, "studios": studio,
                   "n_features": len(state["feature_names"]), "n_train": counts["train"], "n_val": counts["val"],
                   "val_mae": result["val_mae"], "val_rmse": result["val_rmse"],
                   "status": result["status"], "seconds": result["seconds"],
                   "config": str((folder / "logs" / run_id / "config.json").relative_to(ROOT)).replace("\\", "/"),
                   "curves": str((folder / "logs" / run_id / "curvas.csv").relative_to(ROOT)).replace("\\", "/"),
                   "data_sha256": state["dataset_npz_sha256"]}
            rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / "experimentos.csv", index=False)
        print(f"{name}: " + ", ".join(f"s{r['seed']}={r['val_mae']:.4f}" for r in rows[-3:]), flush=True)
    assert all(r["status"] == "complete" for r in rows)
    result = pd.DataFrame(rows)
    summary = {}
    for name, group in result.groupby("case", sort=False):
        summary[name] = {"n_train": int(group.n_train.iloc[0]), "n_val": int(group.n_val.iloc[0]),
                         "n_features": int(group.n_features.iloc[0]), "languages": int(group.languages.iloc[0]),
                         "values": group.sort_values("seed").val_mae.tolist(),
                         "mae_mean": float(group.val_mae.mean()), "mae_std": float(group.val_mae.std(ddof=1))}
    comparisons = (("base_idiomas100", "base_idiomas300"),
                   ("base_idiomas100", "orcamento_nominal"),
                   ("orcamento_nominal", "orcamento_2000"),
                   ("base_idiomas100", "orcamento_2000"),
                   ("orcamento_2000", "orcamento_2000_idiomas300"),
                   ("estudio_controle", "estudio_incluido"))
    gains = {}
    for before, after in comparisons:
        a, b = summary[before], summary[after]
        assert a["n_val"] == b["n_val"] and a["n_train"] == b["n_train"]
        diffs = np.array(a["values"]) - np.array(b["values"])
        gains[f"{before}__to__{after}"] = {"mean": float(diffs.mean()), "std": float(diffs.std(ddof=1)),
                                             "values": diffs.tolist(),
                                             "consistent_by_plan": bool((diffs > 0).all() and diffs.mean() > diffs.std(ddof=1))}
    write_json(OUT / "resumo.json", {"coverage": coverage, "annual_cpi_2000": float(annual.loc[2000]),
                                    "cases": summary, "comparisons": gains, "test_evaluated": False})
    print("Resumo escrito em", OUT / "resumo.json", flush=True)


if __name__ == "__main__":
    main()
