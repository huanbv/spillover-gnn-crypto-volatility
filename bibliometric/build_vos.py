"""Build VOSviewer inputs and a research-gap analysis from the saved OpenAlex records.

Reads data/raw/*.jsonl (see fetch_openalex.py) and writes
  data/processed/works.csv                       one row per paper with concept flags
  vosviewer/<corpus>_corpus.txt, _scores.txt     text corpus (title + abstract) and year/citation scores
  vosviewer/<corpus>.ris                         RIS export (also usable in Zotero / EndNote / VOSviewer)
  vosviewer/thesaurus_terms.txt                  synonym merging and generic-term removal
  vosviewer/concept_map.txt, concept_network.txt curated concept map incl. this study as an item
  results/concept_counts.csv, concept_pairs.csv, gap_combinations.csv, closest_papers.csv

    python build_vos.py
"""
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
RAW, PROC, VOS, RES = ROOT / "data/raw", ROOT / "data/processed", ROOT / "vosviewer", ROOT / "results"

# Curated concepts (regular expressions on lower-case title + abstract + OpenAlex keywords)
CONCEPTS = {
    "cryptocurrency": r"cryptocurrenc|bitcoin|ethereum|\bcrypto",
    "realized volatility": r"reali[sz]ed (?:volatility|variance)",
    "volatility forecasting": r"volatility (?:forecast|predict)|forecasting volatility|predicting volatility",
    "intraday / high-frequency": r"intraday|intra-day|high[- ]frequency|hourly|\b\d+[- ]?min",
    "HAR model": r"\bhar\b|heterogeneous autoregressive",
    "GARCH": r"garch",
    "machine learning": r"machine learning|random forest|gradient boost|lightgbm|xgboost|support vector",
    "deep learning": r"deep learning|lstm|\bgru\b|neural network|transformer",
    "graph neural network": r"graph neural|graph convolution|graph attention|\bgnn|\bgcn\b|\bgat\b|spatio-?temporal graph|graph network",
    "attention mechanism": r"attention mechanism|self-attention|graph attention|attention-based|attention network",
    "volatility spillover": r"spillover",
    "connectedness (Diebold-Yilmaz)": r"connectedness|diebold[- ]yilmaz|diebold and yilmaz|variance decomposition",
    "contagion / systemic risk": r"contagion|systemic risk",
    "financial network": r"network analysis|complex network|minimum spanning|network topology|financial network|network structure",
    "cross-asset information": r"commonality|cross-asset|cross-market|cross-sectional|multivariate volatility|cross-crypto|cross-currency",
    "market stress / crisis": r"crisis|crash|turmoil|market stress|covid|\bftx\b|collapse|extreme event|turbulen",
    "regime switching": r"regime[- ]switch|markov[- ]switch|regime-dependent",
    "model confidence set": r"model confidence set",
    "Diebold-Mariano test": r"diebold[- ]mariano|diebold and mariano",
    "interpretability": r"interpretab|explainab|\bshap\b|attention weight|feature importance",
}
# Concepts covered by the design of this study
STUDY = ["cryptocurrency", "realized volatility", "volatility forecasting", "intraday / high-frequency", "HAR model", "machine learning", "deep learning",
         "graph neural network", "attention mechanism", "volatility spillover", "connectedness (Diebold-Yilmaz)", "contagion / systemic risk", "financial network",
         "cross-asset information", "market stress / crisis", "model confidence set", "Diebold-Mariano test", "interpretability"]
DEEP = ["deep learning", "graph neural network"]

# Combinations that define the gap, from broad to the full design of this study
COMBOS = {
    "C1 crypto + volatility forecasting": ["cryptocurrency", "VOL"],
    "C2 crypto + spillover or connectedness": ["cryptocurrency", "SPILL"],
    "C3 crypto + volatility forecasting + spillover or connectedness": ["cryptocurrency", "VOL", "SPILL"],
    "C4 crypto + graph neural network": ["cryptocurrency", "graph neural network"],
    "C5 graph neural network + volatility forecasting (any asset)": ["graph neural network", "VOL"],
    "C6 graph neural network + spillover or connectedness (any asset)": ["graph neural network", "SPILL"],
    "C7 crypto + graph neural network + volatility forecasting": ["cryptocurrency", "graph neural network", "VOL"],
    "C8 crypto + volatility forecasting + intraday": ["cryptocurrency", "VOL", "intraday / high-frequency"],
    "C9 crypto + graph neural network + spillover or connectedness": ["cryptocurrency", "graph neural network", "SPILL"],
    "C10 graph neural network + connectedness + volatility forecasting": ["graph neural network", "connectedness (Diebold-Yilmaz)", "VOL"],
    "C11 crypto + graph neural network + volatility forecasting + market stress": ["cryptocurrency", "graph neural network", "VOL", "market stress / crisis"],
    "C12 crypto + graph neural network + volatility forecasting + intraday": ["cryptocurrency", "graph neural network", "VOL", "intraday / high-frequency"],
    "C13 full design: crypto + intraday + graph neural network + connectedness + volatility forecasting + market stress": [
        "cryptocurrency", "intraday / high-frequency", "graph neural network", "connectedness (Diebold-Yilmaz)", "VOL", "market stress / crisis"],
}

GENERIC_TERMS = ["code", "pipeline", "record", "label", "http", "figure", "table", "part", "version", "package", "script", "run", "file", "site", "report", "path", "margin", "grid", "target", "task", "claim", "position", "action", "self", "pre", "presence", "perspective", "person", "world", "latter", "master", "register", "learn", "gate", "tier", "authority", "disruption", "station", "update", "ratio", "artifact", "fold", "split", "verification", "controller", "safety", "energy", "characteristic", "specification", "index", "calculation", "significance", "possibility", "guarantee", "training", "transfer", "instrument", "reference", "publication", "query", "seed", "core", "view", "flag", "fraction", "art", "proof", "suite", "i e", "githubcom", "cc by", "license", "repository", "manuscript", "abstract", "paper", "paper proposes", "proposed model", "study", "article", "research", "result", "results", "finding", "approach", "method",
                 "methodology", "purpose", "author", "literature", "case", "number", "use", "addition", "order",
                 "aim", "work", "contribution", "evidence", "fact", "respect", "term", "terms", "rest",
                 "elsevier b.v.", "elsevier", "springer", "copyright", "rights", "taylor", "francis", "wiley", "ltd",
                 "need", "impact", "challenge", "role", "problem", "field", "context", "example", "focus", "benefit",
                 "hand", "output", "practitioner", "policymaker", "novelty", "contrast", "development", "relationship",
                 "behavior", "strategy", "trend", "experiment", "test", "results highlight", "empirical result",
                 "sample", "combination", "march", "thesis", "series", "window", "day", "importance", "insight",
                 "implication", "value", "period", "level", "set", "information", "analysis", "comparison",
                 "investor", "researcher", "year", "time", "way", "effect", "factor", "process", "system", "accuracy", "performance", "prediction", "forecast", "forecasting", "data", "model", "models", "market", "application", "objective",
                 "january", "february", "april", "may", "june", "july", "august", "september", "october", "november", "december",
                 "state", "mechanism", "environment", "area", "domain", "issue", "limitation", "potential", "review", "goal", "end",
                 "novel", "future", "advantage", "deep", "input", "text", "interaction", "technology", "industry", "trade", "trader",
                 "future research", "recent year", "mean", "sum", "variation", "proxy", "ability", "effectiveness", "influence", "weight",
                 "parameter", "integration", "finance", "algorithm", "architecture", "regulator", "particular attention", "advance",
                 "investment decision", "empirical analysis", "comparative analysis", "financial market", "financial data", "financial institution"]
SYNONYMS = {
    "realised volatility": "realized volatility", "realized volatility rv": "realized volatility",
    "rv": "realized volatility", "realized variance": "realized volatility", "realised variance": "realized volatility",
    "long short term memory": "lstm", "long short-term memory": "lstm", "lstm model": "lstm",
    "long short-term memory network": "lstm", "lstm network": "lstm", "gated recurrent unit": "gru",
    "heterogeneous autoregressive model": "har model", "har": "har model", "har rv": "har model",
    "har-rv": "har model", "har-rv model": "har model", "cryptocurrencies": "cryptocurrency",
    "cryptocurrency market": "cryptocurrency", "bitcoin price": "bitcoin", "btc": "bitcoin",
    "garch model": "garch", "garch-type model": "garch", "neural networks": "neural network",
    "artificial neural network": "neural network", "deep learning model": "deep learning",
    "machine learning model": "machine learning", "machine learning method": "machine learning",
    "machine learning technique": "machine learning", "attention mechanisms": "attention mechanism",
    "high frequency data": "high-frequency data", "model confidence set mcs": "model confidence set",
    "mcs": "model confidence set", "concept drift detection": "concept drift", "drift": "concept drift",
    "real time": "real-time", "time series forecasting": "time-series forecasting",
}


def abstract(inv):
    if not inv:
        return ""
    pos = [(p, w) for w, ps in inv.items() for p in ps]
    return " ".join(w for _, w in sorted(pos))


def load():
    rows = {}
    for f in sorted(RAW.glob("*.jsonl")):
        name = f.stem
        for line in f.open(encoding="utf-8"):
            w = json.loads(line)
            r = rows.setdefault(w["id"], {
                "id": w["id"], "doi": (w.get("doi") or "").replace("https://doi.org/", ""),
                "title": (w.get("title") or "").strip(), "year": w.get("publication_year"),
                "type": w.get("type"), "language": w.get("language"), "cited_by": w.get("cited_by_count", 0),
                "source": (((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""),
                "authors": "; ".join(a["author"]["display_name"] for a in w.get("authorships", [])
                                     if a.get("author", {}).get("display_name")),
                "keywords": "; ".join(k["display_name"] for k in w.get("keywords", [])),
                "abstract": abstract(w.get("abstract_inverted_index")), "queries": set()})
            r["queries"].add(name)
    df = pd.DataFrame(rows.values())
    df["queries"] = df["queries"].map(lambda s: "+".join(sorted(s)))
    df = df[(df["language"].fillna("en") == "en") & (df["title"] != "")
            & ~df["type"].isin(["erratum", "paratext", "retraction", "editorial", "letter", "dataset", "software", "software-paper", "other", "peer-review", "reference-entry"])
            & ~df["source"].fillna("").str.contains("Zenodo|Figshare|Dataverse")].reset_index(drop=True)
    df["text"] = (df["title"] + ". " + df["abstract"]).str.replace(r"\s+", " ", regex=True).str.strip()
    blob = (df["text"] + " " + df["keywords"]).str.lower()
    for c, pat in CONCEPTS.items():
        df[c] = blob.str.contains(pat, regex=True)
    df["DEEP"] = df[DEEP].any(axis=1)
    df["VOL"] = df["realized volatility"] | df["volatility forecasting"]
    df["SPILL"] = df["volatility spillover"] | df["connectedness (Diebold-Yilmaz)"]
    df["crypto_focus"] = df["queries"].str.contains("crypto_vol_forecast|crypto_spillover")
    return df


def write_corpus(df, name):
    d = df[df["abstract"] != ""]
    (VOS / f"{name}_corpus.txt").write_text("\n".join(d["text"].str.replace("\n", " ")), encoding="utf-8")
    sc = pd.DataFrame({"score<Avg. pub. year>": d["year"], "score<Avg. citations>": d["cited_by"]})
    sc.to_csv(VOS / f"{name}_scores.txt", sep="\t", index=False)
    lines = []
    for _, r in df.iterrows():
        lines += ["TY  - JOUR", f"TI  - {r['title']}"]
        lines += [f"AU  - {a.strip()}" for a in r["authors"].split(";") if a.strip()]
        lines += [f"PY  - {r['year']}", f"JO  - {r['source']}", f"DO  - {r['doi']}", f"AB  - {r['abstract']}"]
        lines += [f"KW  - {k.strip()}" for k in r["keywords"].split(";") if k.strip()]
        lines += [f"UR  - {r['id']}", "ER  - ", ""]
    (VOS / f"{name}.ris").write_text("\n".join(lines), encoding="utf-8")
    return len(d)


def concept_tables(df):
    names = list(CONCEPTS)
    X = df[names].to_numpy(int)
    n = X.sum(0)
    C = X.T @ X
    N = len(df)
    counts = pd.DataFrame({"concept": names, "papers": n, "share_pct": (100 * n / N).round(1),
                           "avg_year": [round(df.loc[df[c], "year"].mean(), 1) if n[i] else np.nan
                                        for i, c in enumerate(names)],
                           "in_study": [c in STUDY for c in names]})
    pairs = []
    for i, j in itertools.combinations(range(len(names)), 2):
        exp = n[i] * n[j] / N
        pairs.append({"a": names[i], "b": names[j], "co_papers": C[i, j], "expected_if_independent": round(exp, 1),
                      "association_strength": round(C[i, j] / exp, 2) if exp else np.nan,
                      "both_in_study": names[i] in STUDY and names[j] in STUDY})
    return counts, pd.DataFrame(pairs), C


def combos(df):
    out = []
    for label, cs in COMBOS.items():
        m = np.logical_and.reduce([df[c] for c in cs])
        papers = df[m].sort_values("cited_by", ascending=False)
        out.append({"combination": label, "papers": int(m.sum()),
                    "examples": " | ".join(f"{t[:80]} ({y})" for t, y in zip(papers["title"].head(3), papers["year"].head(3)))})
    return pd.DataFrame(out)


def closest(df, k=25):
    """Papers sharing the most concepts of this study: candidates for the positioning table."""
    s = df[STUDY].sum(axis=1)
    d = df.assign(shared_concepts=s,
                  shared=lambda x: x[STUDY].apply(lambda r: ", ".join(c for c in STUDY if r[c]), axis=1))
    return d.sort_values(["shared_concepts", "cited_by"], ascending=False).head(k)[
        ["shared_concepts", "title", "year", "source", "doi", "cited_by", "shared"]]


def concept_vos(df, counts, C):
    """Concept map: items = concepts + this study; links = co-occurrence counts."""
    names = list(CONCEPTS)
    rows = [{"id": i + 1, "label": c, "weight<Papers>": int(counts.loc[i, "papers"]),
             "score<Avg. pub. year>": counts.loc[i, "avg_year"], "score<Study coverage>": int(c in STUDY)}
            for i, c in enumerate(names)]
    hid = len(names) + 1
    rows.append({"id": hid, "label": "This study", "weight<Papers>": int(np.median(counts["papers"])),
                 "score<Avg. pub. year>": 2026, "score<Study coverage>": 2})
    pd.DataFrame(rows).to_csv(VOS / "concept_map.txt", sep="\t", index=False)
    links = [(i + 1, j + 1, int(C[i, j])) for i, j in itertools.combinations(range(len(names)), 2) if C[i, j] > 0]
    # The study is linked to the concepts it covers, with the median link strength, so it sits among them
    med = int(np.median([s for *_, s in links]))
    links += [(names.index(c) + 1, hid, med) for c in STUDY]
    pd.DataFrame(links).to_csv(VOS / "concept_network.txt", sep="\t", index=False, header=False)


def main():
    for d in (PROC, VOS, RES):
        d.mkdir(parents=True, exist_ok=True)
    df = load()
    keep = ["id", "doi", "title", "year", "type", "source", "cited_by", "authors", "keywords", "queries"] + list(CONCEPTS)
    df[keep].to_csv(PROC / "works.csv", index=False, encoding="utf-8-sig")
    th = [("label", "replace by")] + [(k, v) for k, v in SYNONYMS.items()] + [(g, "") for g in GENERIC_TERMS]
    (VOS / "thesaurus_terms.txt").write_text("\n".join(f"{a}\t{b}" for a, b in th), encoding="utf-8")
    n_crypto = write_corpus(df[df["crypto_focus"]], "crypto")
    n_all = write_corpus(df, "all")
    counts, pairs, C = concept_tables(df)
    counts.to_csv(RES / "concept_counts.csv", index=False)
    pairs.sort_values("association_strength").to_csv(RES / "concept_pairs.csv", index=False)
    cr = df[df["crypto_focus"]]
    cc, _, _ = concept_tables(cr)
    cc.to_csv(RES / "concept_counts_crypto.csv", index=False)
    combos(df).to_csv(RES / "gap_combinations.csv", index=False)
    closest(df).to_csv(RES / "closest_papers.csv", index=False, encoding="utf-8-sig")
    concept_vos(df, counts, C)
    print(f"papers: {len(df)} (crypto focus {len(cr)}); corpus lines: crypto {n_crypto}, all {n_all}")
    print(combos(df)[["combination", "papers"]].to_string(index=False))


if __name__ == "__main__":
    main()
