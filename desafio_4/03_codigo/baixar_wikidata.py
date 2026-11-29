"""Consulta créditos e países do Wikidata para os IDs TMDB elegíveis do D4."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
from itertools import batched
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from experimentar import sha, write_json
from final_10_votos import OUT as FINAL

ENDPOINT = "https://query.wikidata.org/sparql"
FIELDS = ("id", "film", "kind", "credit")
PROPERTIES = ("P57", "P58", "P495")


def collect(ids):
    values = " ".join(f'"{movie}"' for movie in sorted(ids))
    kinds = " ".join(f"wdt:{kind}" for kind in PROPERTIES)
    query = f"""SELECT ?id ?film ?kind ?credit WHERE {{
      VALUES ?id {{ {values} }}
      ?film wdt:P4947 ?id .
      OPTIONAL {{
        VALUES ?kind {{ {kinds} }}
        ?film ?kind ?credit .
        FILTER(STRSTARTS(STR(?credit), "http://www.wikidata.org/entity/Q"))
      }}
    }}"""
    request = Request(ENDPOINT + "?" + urlencode({"query": query}), headers={
        "Accept": "text/csv", "User-Agent": "GBC073-TMDB/1.0 (university film metadata research)",
    })
    for attempt in range(4):
        try:
            with urlopen(request, timeout=35) as response:
                reader = csv.DictReader(response.read().decode("utf-8").splitlines())
                if tuple(reader.fieldnames or ()) != FIELDS:
                    raise ValueError("Resposta CSV do Wikidata com cabeçalho inesperado")
                return [normalize(row, ids) for row in reader]
        except (URLError, TimeoutError) as error:
            if attempt == 3 or (isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504)):
                raise
            retry_after = error.headers.get("Retry-After", "") if isinstance(error, HTTPError) else ""
            time.sleep(max(3 * (2 ** attempt), int(retry_after) if retry_after.isdecimal() else 0))


def normalize(row, ids):
    movie = int(row["id"])
    film, kind, credit = (row[field].rsplit("/", 1)[-1] for field in FIELDS[1:])
    valid = (movie in ids and re.fullmatch(r"Q[1-9]\d*", film)
             and ((kind in PROPERTIES and re.fullmatch(r"Q[1-9]\d*", credit)) or not (kind or credit)))
    if not valid:
        raise ValueError(f"Linha inesperada para TMDB {movie}")
    return movie, film, kind, credit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", required=True, type=Path, help="Novo arquivo .csv.gz")
    args = parser.parse_args()
    source = FINAL / "dados" / "aleatorio" / "particoes.csv"
    with source.open(encoding="utf-8", newline="") as handle:
        ids = sorted({int(row["id"]) for row in csv.DictReader(handle)})
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    capture = args.saida.with_suffix(".json")
    if args.saida.exists() or capture.exists():
        parser.error("Use um caminho de coleta novo")
    started = datetime.now(timezone.utc)
    lines = set()
    for number, batch in enumerate(batched(ids, 450), 1):
        lines.update(collect(set(batch)))
        if number % 10 == 0:
            print(f"{number} lotes: {len(lines)} linhas", flush=True)
        time.sleep(0.2)
    with gzip.open(args.saida, "xt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerows(sorted(lines))
    write_json(capture, {
        "fonte": ENDPOINT, "licenca": "CC0 (dados estruturados)",
        "inicio_utc": started.isoformat(), "fim_utc": datetime.now(timezone.utc).isoformat(),
        "ids_consultados": len(ids), "propriedades": PROPERTIES, "tamanho_maximo_lote": 450,
        "linhas": len(lines), "sha256_coleta": sha(args.saida), "sha256_fonte_ids": sha(source),
    })


if __name__ == "__main__":
    main()
