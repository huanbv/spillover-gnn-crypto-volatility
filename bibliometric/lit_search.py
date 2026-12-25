"""Targeted literature search on OpenAlex for the related-work section (titles, venues, DOIs, abstracts saved for reading)."""
import json, sys, time, urllib.parse, urllib.request
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
H = {"User-Agent": "literature-review/1.0"}
OUT = Path(__file__).resolve().parent / "lit_search.jsonl"
Q = ["graph neural network realized volatility forecasting spillover",
     "graph neural network cryptocurrency volatility forecasting",
     "volatility spillover cryptocurrency connectedness",
     "spatio-temporal graph neural network financial volatility",
     "graph HAR realized volatility network",
     "cryptocurrency systemic risk contagion network",
     "dynamic connectedness cryptocurrency extreme events",
     "realized volatility forecasting machine learning cryptocurrency high-frequency",
     "multivariate realized volatility forecasting deep learning spillover",
     "graph attention network stock volatility prediction"]
seen = set(); n = 0
with open(OUT, "w", encoding="utf-8") as f:
    for q in Q:
        time.sleep(4)
        u = "https://api.openalex.org/works?" + urllib.parse.urlencode(dict(search=q, per_page=25, sort="relevance_score:desc",
            select="id,title,publication_year,doi,primary_location,cited_by_count,type,authorships,abstract_inverted_index"))
        try: res = json.load(urllib.request.urlopen(urllib.request.Request(u, headers=H), timeout=60))["results"]
        except Exception as e: print("ERR", q, e); continue
        for w in res:
            if w["id"] in seen or not w["title"]: continue
            seen.add(w["id"]); n += 1
            idx = w.get("abstract_inverted_index") or {}
            ab = " ".join(k for _, k in sorted((p, k) for k, v in idx.items() for p in v))
            venue = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
            rec = dict(q=q, title=w["title"], year=w["publication_year"], doi=w["doi"], venue=venue, cites=w["cited_by_count"], type=w["type"],
                       authors=[a["author"]["display_name"] for a in w["authorships"][:6]], abstract=ab[:1500])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(w["publication_year"], w["cited_by_count"], "|", w["title"][:100], "|", venue, "|", w["doi"])
print(n, "records")
