"""Resumo atual com a baseline definida no plano, sem treinar ou reavaliar testes."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROUND = Path(__file__).resolve().parent.parent / "04_resultados/rodada_duracao_completa"


def resumo_atual():
    final = ROUND / "protocolo_final"
    runs = pd.read_csv(final / "experimentos.csv")
    base = runs.loc[runs.phase.eq("baseline")].sort_values("seed")
    assert set(base.optimizer) == {"adam"} and set(base.schedule) == {"constant"}
    assert set(base.lr) == {0.001} and base.seed.tolist() == [17, 29, 43]
    assert set(base.steps) == {2400} and set(base.batch_size) == {128}
    old = json.loads((ROUND / "finalista_muon/resumo.json").read_text(encoding="utf-8"))
    selection = {k: v for k, v in old.items() if k not in
                 {"sgd_plain", "paired_gain_over_sgd", "paired_gain_mean", "paired_gain_std", "positive_seed_count"}}
    values = base.val_mae.to_numpy()
    baseline = {"optimizer": "adam", "schedule": "constant", "lr": .001,
                "seeds": base.seed.tolist(), "run_ids": base.run_id.tolist(), "values": values.tolist(),
                "mean": float(values.mean()), "std": float(values.std(ddof=1)),
                "source": "protocolo_final/plano.json e execuções phase=baseline"}
    chosen = selection["chosen_finalist"]
    chosen_rows = runs.set_index("run_id").loc[chosen["run_ids"]]
    assert chosen_rows.seed.tolist() == baseline["seeds"]
    assert np.allclose(chosen_rows.val_mae, chosen["values"], rtol=0, atol=1e-12)
    gain = values - np.asarray(chosen["values"])
    return {**selection, "baseline": baseline, "paired_gain_over_baseline": gain.tolist(),
            "paired_gain_mean": float(gain.mean()), "paired_gain_std": float(gain.std(ddof=1)),
            "positive_seed_count": int((gain > 0).sum()), "test_recomputed": False}


def salvar_resumo():
    result = resumo_atual()
    (ROUND / "resumo_apresentacao.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(salvar_resumo(), ensure_ascii=False, indent=2))
