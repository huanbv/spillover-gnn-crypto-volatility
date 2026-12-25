"""Download the literature corpus from OpenAlex and keep the raw records for reuse.

Each query is saved as data/raw/<name>.jsonl (one OpenAlex work per line) together with
data/raw/<name>.meta.json (query, date, record count), so maps can be rebuilt later without
downloading again. Re-running skips queries that are already saved unless --refresh is given.

    python fetch_openalex.py            # download missing queries
    python fetch_openalex.py --refresh  # download everything again (new snapshot)
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://api.openalex.org/works"
RAW = Path(__file__).parent / "data" / "raw"
YEARS = "2012-2026"
FIELDS = ("id,doi,title,publication_year,type,language,cited_by_count,authorships,primary_location,"
          "keywords,topics,abstract_inverted_index,referenced_works")

CRYPTO = "cryptocurrency OR cryptocurrencies OR bitcoin OR ethereum OR crypto"
VOL = '"realized volatility" OR "realised volatility" OR "realized variance" OR "volatility forecasting" OR "volatility prediction" OR "forecasting volatility"'
SPILL = 'spillover OR spillovers OR connectedness OR contagion OR "systemic risk"'
GRAPH = '"graph neural network" OR "graph neural networks" OR "graph convolutional" OR "graph attention" OR GNN OR "spatio-temporal graph" OR "spatiotemporal graph"'
FINV = 'volatility OR "realized variance" OR "stock market" OR financial OR cryptocurrency'

QUERIES = {
    # Focus corpus: cryptocurrency volatility forecasting and cryptocurrency spillovers
    "crypto_vol_forecast": f"({CRYPTO}) AND ({VOL})",
    "crypto_spillover": f"({CRYPTO}) AND ({SPILL}) AND volatility",
    # Graph neural networks for volatility and financial time series (any asset)
    "gnn_volatility": f"({GRAPH}) AND ({FINV})",
    # Spillover-based volatility forecasting (any asset)
    "spillover_forecast": f"({SPILL}) AND ({VOL})",
}


def fetch(name, query, api_key=None):
    params = {"filter": f"title_and_abstract.search:{query},publication_year:{YEARS}",
              "per_page": 100, "page": 1, "select": FIELDS}
    if api_key:
        params["api_key"] = api_key
    out, n, total = RAW / f"{name}.jsonl", 0, None
    with out.open("w", encoding="utf-8") as f:
        while True:
            for attempt in range(120):
                try:
                    r = requests.get(API, params=params, timeout=120)
                except requests.RequestException as e:
                    print(f"  page {params['page']}: {type(e).__name__}; retrying", flush=True); time.sleep(20); continue
                if r.status_code == 200:
                    break
                wait = int(r.headers.get("Retry-After", 30)) + 10
                print(f"  page {params['page']}: HTTP {r.status_code}; waiting {wait} s", flush=True)
                time.sleep(wait)
            r.raise_for_status()
            j = r.json()
            total = j["meta"]["count"]
            for w in j["results"]:
                f.write(json.dumps(w, ensure_ascii=False) + "\n")
                n += 1
            if not j["results"] or n >= total:
                break
            params["page"] += 1
            time.sleep(3.0)
    meta = {"name": name, "query": query, "years": YEARS, "records": n, "openalex_count": total,
            "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "api": API}
    (RAW / f"{name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{name}: {n} records (OpenAlex count {total})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--api-key", help="optional OpenAlex API key (higher daily limit)")
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    for name, q in QUERIES.items():
        if (RAW / f"{name}.meta.json").exists() and not a.refresh:
            print(f"{name}: already saved, skipped")
            continue
        fetch(name, q, a.api_key)


if __name__ == "__main__":
    main()
