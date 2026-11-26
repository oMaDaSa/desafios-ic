"""Incorpora os pesos e o pré-processamento do checkpoint final ao HTML local."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import torch

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "04_resultados" / "final_10_votos"
SLIDE = ROOT / "02_apresentacao" / "apresentacao_trabalho_final.html"
SOURCE = Path(__file__).with_name("recursos") / "construtor.js"
GENRES = {
    "12": "Aventura", "14": "Fantasia", "16": "Animação", "18": "Drama", "27": "Terror",
    "28": "Ação", "35": "Comédia", "36": "História", "37": "Faroeste", "53": "Suspense",
    "80": "Crime", "99": "Documentário", "878": "Ficção científica", "9648": "Mistério",
    "10402": "Música", "10749": "Romance", "10751": "Família", "10752": "Guerra", "10770": "Cinema TV",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def export():
    prep = read(FINAL / "dados" / "aleatorio" / "preprocessamento.json")
    selection = read(FINAL / "selecao.json")
    recipe, seed = selection["escolhida"], selection["semente_teste"]
    if recipe != "muon_sem_pessoas":
        raise ValueError("A interface atual representa o checkpoint final sem direção e elenco")
    folder = FINAL / "logs" / "aleatorio" / recipe / f"s{seed}"
    checkpoint = folder / "modelo.pt"
    config = read(folder / "resultado.json")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    features = [name for name in prep["atributos"] if not name.startswith(("direcao_", "elenco_"))]
    assert len(features) == config["entradas"] == weights["hidden.0.weight"].shape[1]
    payload = {
        "checkpoint": config["execucao"], "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "features": features, "numeric": prep["estatisticas_treino"],
        "categories": {key: prep["categorias_treino"][key]["colunas"] for key in ("idioma", "produtora")},
        "genres": sorted(GENRES.items(), key=lambda pair: pair[1].casefold()),
        "center": config["media_treino"],
        "layers": [{
            "weights": weights[f"{name}.weight"].tolist(),
            "bias": weights[f"{name}.bias"].tolist(),
        } for name in ("hidden.0", "hidden.1", "hidden.2", "head")],
    }
    html = SLIDE.read_text(encoding="utf-8")
    values = {
        "model-data": json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c"),
        "builder-code": SOURCE.read_text(encoding="utf-8"),
    }
    for key, value in values.items():
        pattern = rf'(<script\b[^>]*\bid="{key}"[^>]*>).*?(</script>)'
        html, count = re.subn(pattern, lambda match: match[1] + "\n" + value + "\n" + match[2],
                              html, flags=re.DOTALL)
        assert count == 1, key
    SLIDE.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    export()
