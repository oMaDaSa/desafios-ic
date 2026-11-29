"""Avalia a viabilidade de uma janela fixa após estreia com dados do MovieLens."""
from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from experimentar import sha, write_json
from final_10_votos import OUT as FINAL, RESULTS

SOURCE = "https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html"
SHA256 = "696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436"


def pilot(path):
    if sha(path) != SHA256:
        raise ValueError("O ZIP difere da edição MovieLens Latest Small de setembro de 2018")
    with (
        ZipFile(path) as archive,
        archive.open("ml-latest-small/ratings.csv") as ratings,
        archive.open("ml-latest-small/links.csv") as links,
    ):
        scores = pd.read_csv(ratings)
        bridge = pd.read_csv(links).dropna(subset=["tmdbId"])
    if not bridge.movieId.is_unique:
        raise ValueError("Mais de uma associação por ID MovieLens")
    bridge = bridge.loc[~bridge.tmdbId.duplicated(keep=False), ["movieId", "tmdbId"]]
    t = pd.read_csv(FINAL / "dados" / "aleatorio" / "particoes.csv", usecols=["id", "release_date"])
    t = t.rename(columns={"id": "tmdbId"})
    t["release_date"] = pd.to_datetime(t["release_date"], utc=True)
    linked = t.merge(bridge, on="tmdbId", validate="one_to_one")
    scores["date"] = pd.to_datetime(scores["timestamp"], unit="s", utc=True).dt.floor("D")
    start, end = scores.date.min(), scores.date.max()
    days = (90, 365)
    eligible = linked.loc[linked.release_date.ge(start) & (linked.release_date + pd.Timedelta(days=364)).le(end)]
    data = scores.merge(eligible[["movieId", "release_date"]], on="movieId", validate="many_to_one")
    if data.duplicated(["movieId", "userId"]).any():
        raise ValueError("Mais de uma avaliação por usuário e filme")
    data["age"] = (data.date - data.release_date).dt.days
    counts = {}
    groups = {}
    for day in days:
        subset = data.loc[data.age.between(0, day - 1)].groupby("movieId")["rating"]
        groups[day] = subset.agg(["size", "mean"])
        counts[str(day)] = {f"{k}+": int(groups[day]["size"].ge(k).sum()) for k in (1, 5, 10, 20)}
    at_90 = groups[90].loc[groups[90]["size"].ge(5), "mean"]
    at_365 = groups[365]["mean"].loc[at_90.index]
    if at_90.empty:
        raise ValueError("Sem filmes com pelo menos cinco votos aos 90 dias")
    distance = ((at_365 - at_90) * 2).abs()
    return {
        "fonte": SOURCE, "sha256_zip": SHA256, "filmes_tmdb_10+": len(t),
        "filmes_com_juncao_unica": len(linked), "filmes_janela_completa": len(eligible),
        "datas_arquivo": [start.date().isoformat(), end.date().isoformat()], "cobertura": counts,
        "90_vs_365_entre_filmes_com_5_ou_mais_aos_90": {
            "filmes": len(distance), "media_diferenca_absoluta_escala_0_a_10": float(distance.mean()),
            "p50_p90": np.quantile(distance, [0.5, 0.9]).tolist(),
            "fracao_muda_0_5_ou_mais": float(distance.ge(0.5).mean()),
        },
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--saida", type=Path, default=RESULTS / "piloto_janela.json")
    args = parser.parse_args()
    report = pilot(args.zip)
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.saida, report)


if __name__ == "__main__":
    main()
