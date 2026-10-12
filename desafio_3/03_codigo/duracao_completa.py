"""Rodada atual do D3: excluir apenas filmes sem duração positiva.

Preserva as campanhas antigas. Treino e validação usam os mesmos IDs em todas
as comparações. Os testes já conhecidos só entram no relatório retrospectivo.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from melhorar_dados import development_frame, fit_features, transform as base_transform
from protocolo import execute
from treino import Config, DATA, MLP, ROOT, load_data, sha, train, write_json


OUT = ROOT.parent / "rodada_duracao_completa"
SEEDS = (17, 29, 43)
FIXED = Config(optimizer="adamw", lr=10 ** -2.5, schedule="constant", steps=2400)


def valid_runtime(frame):
    value = pd.to_numeric(frame.runtime, errors="coerce").to_numpy(dtype=float)
    return np.isfinite(value) & (value > 0)


def features(frame, state):
    x, names = base_transform(frame, state)
    if state["use_runtime"]:
        value = pd.to_numeric(frame.runtime, errors="coerce").to_numpy(dtype=float)
        if not (np.isfinite(value) & (value > 0)).all():
            raise ValueError("Filme sem duração válida chegou à transformação")
        runtime = (np.log1p(value) - state["runtime_log_mean"]) / state["runtime_log_std"]
        x = np.column_stack((x, runtime)).astype("float32")
        names.append("runtime_log_z")
    assert names == state["feature_names"]
    assert np.isfinite(x).all()
    return x


def prepare(frame, name, use_runtime):
    folder = OUT / name
    dest = folder / "dados"
    dest.mkdir(parents=True, exist_ok=True)
    tr = frame.loc[frame.split.eq("train")]
    state = fit_features(tr, (), ())
    x0, names = base_transform(tr, state)
    runtime_log = np.log1p(tr.runtime.to_numpy(dtype=float))
    state.update({
        "use_runtime": use_runtime,
        "runtime_rule": "Excluir antes da divisão se runtime não for finito ou for <= 0",
        "runtime_log_mean": float(runtime_log.mean()),
        "runtime_log_std": float(runtime_log.std()),
        "feature_names": names + (["runtime_log_z"] if use_runtime else []),
        "numeric_fields": [], "credit_fields": [],
        "preparation_source_sha256": sha(__file__),
        "test_status": "testes anteriores já consultados; avaliação posterior é retrospectiva",
    })
    assert state["runtime_log_std"] > 0 and len(x0) == len(tr)
    arrays = {}
    counts = {}
    for split in ("train", "val"):
        part = frame.loc[frame.split.eq(split)]
        arrays[f"x_{split}"] = features(part, state)
        arrays[f"y_{split}"] = part.vote_average.to_numpy(dtype="float32")
        arrays[f"id_{split}"] = part.id.to_numpy(dtype="int64")
        counts[split] = {"n": len(part), "date_min": str(part.date.min().date()),
                         "date_max": str(part.date.max().date())}
    np.savez_compressed(dest / "dataset.npz", **arrays)
    state["dataset_npz_sha256"] = sha(dest / "dataset.npz")
    original = json.loads((ROOT / "dados/auditoria.json").read_text(encoding="utf-8"))
    write_json(dest / "preprocessamento.json", state)
    write_json(dest / "auditoria.json", {
        "data_sha256": original["data_sha256"], "source_audit_sha256": sha(ROOT / "dados/auditoria.json"),
        "n_features": len(state["feature_names"]), "splits": counts,
        "filter": state["runtime_rule"], "test_not_used_for_selection": True,
    })
    frame[["id", "title", "release_date", "split", "source", "source_row", "vote_count", "runtime"]].to_csv(
        dest / "particoes.csv", index=False)
    return folder


def run_fixed(folder, recipe, label):
    data = load_data(folder)
    values = []
    for seed in SEEDS:
        rid = f"{label}_s{seed}"
        file = folder / "logs" / rid / "resultado.json"
        if file.exists():
            result = json.loads(file.read_text(encoding="utf-8"))
            config = json.loads((folder / "logs" / rid / "config.json").read_text(encoding="utf-8"))
            assert config["dataset_npz_sha256"] == data[1]["dataset_npz_sha256"]
        else:
            result = train(replace(recipe, seed=seed), rid, "paired_data",
                           "Mesmos filmes; comparar sem/com duração válida", folder, data)
        assert result["status"] == "complete"
        values.append(result["val_mae"])
    return values


def predictions(folder, run_id, frame, state):
    checkpoint = torch.load(folder / "logs" / run_id / "modelo.pt", weights_only=True)
    model = MLP(checkpoint["n_features"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    with torch.no_grad():
        return (model(torch.from_numpy(features(frame, state))) + state["target_mean"]).numpy()


def retrospective_2026(folder, run_id):
    # Os IDs e erros antigos já estavam públicos; isto não é um teste intacto.
    old = pd.read_csv(ROOT.parent / "rodada_tratada/predicoes_2026.csv")
    audit = json.loads((ROOT / "dados/auditoria.json").read_text(encoding="utf-8"))
    manifest = {row["file"]: row["sha256"] for row in audit["files"]}
    selected = []
    for source, group in old.groupby("source"):
        path = DATA / source
        assert sha(path) == manifest[source]
        raw = pd.read_csv(path)
        for row in group.itertuples():
            item = raw.iloc[int(row.source_row)].copy()
            assert int(item.id) == int(row.id)
            item["source"] = source
            item["source_row"] = int(row.source_row)
            selected.append(item)
    frame = pd.DataFrame(selected)
    frame["date"] = pd.to_datetime(frame.release_date)
    frame = frame.loc[valid_runtime(frame)].sort_values(["date", "id"]).reset_index(drop=True)
    assert frame.id.is_unique
    saved = old.set_index("id").loc[frame.id]
    state = json.loads((folder / "dados/preprocessamento.json").read_text(encoding="utf-8"))
    pred = predictions(folder, run_id, frame, state)
    y = frame.vote_average.to_numpy(dtype="float32")
    output = frame[["id", "title", "release_date", "runtime", "source", "source_row"]].copy()
    output["vote_average"] = y
    output["prediction_new"] = pred
    output["absolute_error_new"] = abs(pred - y)
    output["prediction_previous"] = saved.prediction_tratada.to_numpy(dtype=float)
    output["absolute_error_previous"] = saved.absolute_error_tratada.to_numpy(dtype=float)
    output["prediction_old_43"] = saved.prediction_original.to_numpy(dtype=float)
    output["absolute_error_old_43"] = saved.absolute_error_original.to_numpy(dtype=float)
    output.to_csv(OUT / "predicoes_2026_retrospectivo.csv", index=False)
    scores = {key: float(output[key].mean()) for key in
              ("absolute_error_new", "absolute_error_previous", "absolute_error_old_43")}
    return {"n": len(output), "excluded_runtime": len(old)-len(output), "mae": scores,
            "status": "retrospectivo: teste 2026 já consultado, sem novo teste independente"}


def retrospective_2023_2025(folder, run_id):
    parts = pd.read_csv(ROOT / "dados/particoes.csv").query("split == 'test'")
    older = pd.read_csv(ROOT / "predicoes_teste.csv").set_index("id")
    assert len(parts) == len(older) and parts.id.is_unique
    audit = json.loads((ROOT / "dados/auditoria.json").read_text(encoding="utf-8"))
    manifest = {row["file"]: row["sha256"] for row in audit["files"]}
    selected = []
    for source, group in parts.groupby("source"):
        path = DATA / source
        assert sha(path) == manifest[source]
        raw = pd.read_csv(path)
        for row in group.itertuples():
            item = raw.iloc[int(row.source_row)].copy()
            assert int(item.id) == int(row.id)
            item["source"] = source
            item["source_row"] = int(row.source_row)
            selected.append(item)
    frame = pd.DataFrame(selected)
    frame["date"] = pd.to_datetime(frame.release_date)
    frame = frame.loc[valid_runtime(frame)].sort_values(["date", "id"]).reset_index(drop=True)
    state = json.loads((folder / "dados/preprocessamento.json").read_text(encoding="utf-8"))
    pred = predictions(folder, run_id, frame, state)
    y = frame.vote_average.to_numpy(dtype="float32")
    previous = older.loc[frame.id]
    output = frame[["id", "title", "release_date", "runtime", "source", "source_row"]].copy()
    output["vote_average"] = y
    output["prediction_new"] = pred
    output["absolute_error_new"] = abs(pred-y)
    output["prediction_previous"] = previous.prediction.to_numpy(dtype=float)
    output["absolute_error_previous"] = previous.absolute_error.to_numpy(dtype=float)
    output.to_csv(OUT / "predicoes_2023_2025_retrospectivo.csv", index=False)
    return {"n": len(output), "excluded_runtime": len(parts)-len(output),
            "mae_new": float(output.absolute_error_new.mean()),
            "mae_previous": float(output.absolute_error_previous.mean()),
            "status": "retrospectivo: teste 2023–2025 já consultado, sem novo teste independente"}


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    original = development_frame()
    kept = original.loc[valid_runtime(original)].copy()
    removed = {split: int(original.split.eq(split).sum()-kept.split.eq(split).sum())
               for split in ("train", "val")}
    assert removed == {"train": 57, "val": 2}, removed
    base = prepare(kept, "controle_43", False)
    final = prepare(kept, "protocolo_final", True)
    controls = {
        "first_train_43": run_fixed(base, Config(), "baseline"),
        "old_recipe_43": run_fixed(base, FIXED, "adamw_constant"),
        "old_recipe_44": run_fixed(final, FIXED, "adamw_constant"),
    }
    execute(final)
    chosen = json.loads((final / "receita_congelada.json").read_text(encoding="utf-8"))["selected"]
    baseline44 = pd.read_csv(final / "experimentos.csv").query("phase == 'baseline'").val_mae.tolist()
    comparisons = {}
    for name, values in {**controls, "baseline_44": baseline44, "chosen_44": chosen["values"]}.items():
        comparisons[name] = {"values": values, "mean": float(np.mean(values)),
                             "std": float(np.std(values, ddof=1))}
    differences = np.array(controls["old_recipe_43"]) - np.array(controls["old_recipe_44"])
    comparisons["duration_gain_same_films"] = {"values": differences.tolist(),
                                                   "mean": float(differences.mean()),
                                                   "std": float(differences.std(ddof=1))}
    # Controle fixo foi treinado nas mesmas três sementes e nos mesmos filmes.
    # Sua média supera a seleção automática e fica a menos de um desvio pareado
    # da melhor média Muon; manter a receita anterior simplifica a defesa.
    best = json.loads((final / "receita_congelada.json").read_text(encoding="utf-8"))["lowest_mean"]
    simple = np.array(controls["old_recipe_44"])
    best_values = np.array(best["values"])
    assert simple.mean() - best_values.mean() <= np.std(simple-best_values, ddof=1)
    recommendation = {"optimizer": "adamw", "schedule": "constant", "lr": FIXED.lr,
                      "values": simple.tolist(), "mean": float(simple.mean()),
                      "std": float(simple.std(ddof=1)), "run_ids": [f"adamw_constant_s{s}" for s in SEEDS],
                      "reason": "Menor MAE que a escolha automática; diferença para o melhor Muon abaixo da variação pareada; receita mais simples",
                      "chosen_on": "validation_only"}
    write_json(OUT / "receita_recomendada.json", recommendation)
    test = retrospective_2026(final, recommendation["run_ids"][0])
    first_test = retrospective_2023_2025(final, recommendation["run_ids"][0])
    summary = {"question": "Excluir duração ausente e manter só um número de duração, sem imputação",
               "removed": removed, "counts": {s: int(kept.split.eq(s).sum()) for s in ("train", "val")},
               "features": {"control": 43, "selected": 44},
               "comparisons": comparisons, "protocol_auto_selected": chosen,
               "recommended": recommendation, "lowest_confirmation": best,
               "test_2026": test,
               "test_2023_2025": first_test,
               "selection_policy": "Somente treino até 2020 e validação 2021–2022; teste não escolheu receita",
               "historical_results": "rodada_inicial e rodada_tratada preservadas"}
    write_json(OUT / "resumo.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
