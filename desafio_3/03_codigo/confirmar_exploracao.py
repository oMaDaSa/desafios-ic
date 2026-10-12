"""Compara SGD, AdamW recomendado e AdamW exploratório em dez sementes pareadas."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from sgd_referencia import run as run_sgd
from treino import Config, load_data, train, write_json

ROOT = Path(__file__).resolve().parent.parent
FINAL = ROOT / "04_resultados/rodada_duracao_completa/protocolo_final"
OUT = ROOT / "04_resultados/exploracao_taxas_20261012"
OLD_SEEDS = (17, 29, 43)
NEW_SEEDS = (53, 67, 79, 97, 101, 127, 149)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_or_read(cfg, run_id, dataset, plain=False):
    target = OUT / "logs" / run_id / "resultado.json"
    if target.exists():
        return read(target)
    if plain:
        return run_sgd(cfg, run_id, "exploratory_confirmation", OUT, dataset)
    return train(cfg, run_id, "exploratory_confirmation",
                 "comparar receitas em sete sementes adicionais",
                 out=OUT, dataset=dataset)


def main():
    dataset = load_data(OUT)
    basic = read(FINAL / "sgd_plain_resumo.json")
    recommended = read(ROOT / "04_resultados/rodada_duracao_completa/resumo.json")["recommended"]
    first = read(OUT / "resumo.json")
    candidate = next(item for item in first["recipes"] if item["name"] == "adamw_aquec_cos_0p0316")
    assert tuple(basic["seeds"]) == OLD_SEEDS
    assert basic["data_sha256"] == dataset[2]["data_sha256"]
    assert recommended["optimizer"] == "adamw" and recommended["schedule"] == "constant"
    sgd_values = list(basic["values"])
    adamw_values = list(candidate["val_mae"])
    recommended_values = list(recommended["values"])
    for seed in NEW_SEEDS:
        sgd_cfg = replace(Config(), optimizer="sgd_plain", schedule="constant",
                          lr=basic["lr_selected"], seed=seed, steps=2400)
        adamw_cfg = replace(Config(), optimizer="adamw", schedule="warmup_cosine",
                            lr=candidate["lr"], seed=seed, steps=2400)
        recommended_cfg = replace(Config(), optimizer="adamw", schedule="constant",
                                  lr=recommended["lr"], seed=seed, steps=2400)
        sgd = run_or_read(sgd_cfg, f"sgd_plain_paired_s{seed}", dataset, plain=True)
        adamw = run_or_read(adamw_cfg, f"adamw_aquec_cos_0p0316_s{seed}", dataset)
        old = run_or_read(recommended_cfg, f"adamw_const_original_s{seed}", dataset)
        assert sgd["status"] == adamw["status"] == old["status"] == "complete"
        assert sgd["data_sha256"] == adamw["data_sha256"] == old["data_sha256"] == basic["data_sha256"]
        assert sgd["batch_order_sha256"] == adamw["batch_order_sha256"] == old["batch_order_sha256"]
        assert sgd["initial_parameters_sha256"] == adamw["initial_parameters_sha256"] == old["initial_parameters_sha256"]
        sgd_values.append(sgd["val_mae"])
        adamw_values.append(adamw["val_mae"])
        recommended_values.append(old["val_mae"])
    gain = np.asarray(sgd_values) - np.asarray(adamw_values)
    gain_over_recommended = np.asarray(recommended_values) - np.asarray(adamw_values)
    report = {"status": "exploratorio; mesma validacao usada na busca, sem novo teste independente",
              "seeds": list(OLD_SEEDS + NEW_SEEDS), "steps": 2400, "batch_size": 128,
              "sgd_optimizer": "SGD sem momento, taxa constante 0.03162277660168379",
              "adamw_optimizer": "AdamW, warmup_cosine, taxa 0.03162277660168379",
              "sgd_mae": sgd_values, "adamw_mae": adamw_values,
              "recommended_adamw_mae": recommended_values,
              "sgd_mean": float(np.mean(sgd_values)), "sgd_std": float(np.std(sgd_values, ddof=1)),
              "adamw_mean": float(np.mean(adamw_values)), "adamw_std": float(np.std(adamw_values, ddof=1)),
              "recommended_adamw_mean": float(np.mean(recommended_values)),
              "recommended_adamw_std": float(np.std(recommended_values, ddof=1)),
              "paired_gain": gain.tolist(), "paired_gain_mean": float(np.mean(gain)),
              "paired_gain_std": float(np.std(gain, ddof=1)),
              "positive_seed_count": int((gain > 0).sum()),
              "gain_over_recommended_by_seed": gain_over_recommended.tolist(),
              "gain_over_recommended_mean": float(np.mean(gain_over_recommended)),
              "gain_over_recommended_std": float(np.std(gain_over_recommended, ddof=1)),
              "better_than_recommended_seed_count": int((gain_over_recommended > 0).sum()),
              "new_seed_gain_over_recommended_mean": float(np.mean(gain_over_recommended[3:])),
              "new_seed_gain_over_recommended_std": float(np.std(gain_over_recommended[3:], ddof=1)),
              "new_seed_better_than_recommended_count": int((gain_over_recommended[3:] > 0).sum())}
    write_json(OUT / "confirmacao_ampliada.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
