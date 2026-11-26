"""Compara o construtor no navegador com a preparação e inferência do PyTorch."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_codigo"))
from experimentar import PLAN, load_partition, project, sha
from explorar_mae import RESULTS, read_json
from preparar_dados import SOURCE, parse_names, read_movies
from treino import MLP


def test_cases():
    final = RESULTS / "final_10_votos"
    kept = final / "dados" / "aleatorio"
    table = pd.read_csv(kept / "particoes.csv").query("split == 'test'").reset_index(drop=True)
    (x, _), names = load_partition(kept / "test.npz")
    kept_columns = [name for name in names if not name.startswith(("direcao_", "elenco_"))]
    x, _ = project((x, None), names, "muon_sem_pessoas")
    torch.set_num_threads(1)
    folder = final / "logs" / read_json(final / "teste.json")["aleatorio"]["execucao"]
    checkpoint = folder / "modelo.pt"
    model = MLP(x.shape[1])
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    raw, _ = read_movies(SOURCE, {**read_json(PLAN), "minimo_votos": 10})
    raw = raw.set_index("id").loc[table.id]
    indices = {0, 41, len(x) - 1}
    for key in ("duracao_ausente", "orcamento_ausente", "produtora_outro",
                "produtora_ausente", "genero_ausente", "idioma_outro"):
        column = x[:, kept_columns.index(key)].numpy()
        for target in (0, 1):
            matches = np.flatnonzero(column == target)
            if matches.size:
                indices.add(int(matches[0]))
    cases = []
    center = read_json(folder / "resultado.json")["media_treino"]
    for index in sorted(indices):
        movie = raw.iloc[index]
        features = {
            "ano": movie.release_date.year, "mes": movie.release_date.month,
            "generos": [] if pd.isna(movie.genre_ids) else read_genres(movie.genre_ids),
            "idioma": next(iter(parse_names(movie.original_language)), "") if pd.notna(movie.original_language) else "",
            "duracao": None if pd.isna(movie.runtime) else float(movie.runtime),
            "orcamento": None if pd.isna(movie.budget) else float(movie.budget),
            "produtoras": sorted(parse_names(movie.production_companies)) if pd.notna(movie.production_companies) else [],
        }
        with torch.no_grad():
            prediction = float(model(x[index:index + 1]) + center)
        cases.append({"filme": features, "x": x[index].tolist(), "nota": prediction})
    return {"casos": cases, "sha256": sha(checkpoint)}


def read_genres(text):
    import re
    return re.findall(r"\d+", text)


def assert_browser_matches(page, expected):
    observed = page.evaluate("""tests => ({
        hash: movieModel.sha256,
        previsoes: tests.map(({filme}) => ({x: Array.from(movieFeatures(filme)), nota: predictMovie(filme)}))
    })""", expected["casos"])
    assert observed["hash"] == expected["sha256"]
    for actual, target in zip(observed["previsoes"], expected["casos"], strict=True):
        np.testing.assert_allclose(actual["x"], target["x"], atol=1e-6, rtol=0)
        assert abs(actual["nota"] - target["nota"]) < 1e-5, (actual["nota"], target["nota"])
