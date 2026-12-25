"""Robustness checks for the graph networks (Section 7.5).

  eval_contrast.csv   Diebold-Mariano tests for planned pairwise contrasts between graph variants (MSE and QLIKE, by regime)
  eval_sub2024.csv    losses on the test years 2024 to September 2026, when every model has at least two years of training data
  eval_seed.csv       loss of each seed and of the seed average
  gnn_cost.csv        epochs and training seconds per run (Kaggle T4 GPU)

    python robust.py
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
import common as cm
import evaluate as E

CONTRASTS = [("GNN-spill", "GNN-spill_shuf"), ("GNN-spill", "GNN-uniform"), ("GNN-spill", "GNN-corr"), ("GNN-spill", "GNN-none"),
             ("GNN-spillatt", "GNN-spill"), ("GNN-spillgnn", "GNN-spillatt"), ("GNN-spillgnn", "GNN-none"), ("GNN-adaptive", "GNN-none")]


def daily(P, y, msk, m, loss, day, times):
    lmat = np.where(msk, (P[m] - y) ** 2 if loss == "mse" else cm.qlike(np.where(msk, y, 0), np.where(msk, P[m], 0)), np.nan)
    keep = msk.any(1)
    return pd.Series(np.nanmean(lmat, 1), index=times)[keep].groupby(day[keep]).mean()


def main():
    Pn = cm.panel(); times = Pn["times"]; _, _, tci = cm.graphs(times)
    reg, _ = E.regimes(Pn, times, tci)
    test = np.asarray(times.year >= 2023); later = np.asarray(times.year >= 2024)
    day = times.floor("D")
    con, sub, seed = [], [], []
    for h in cm.HORIZONS:
        y = Pn["Y"][h]; P = E.load_preds(h)
        main_models = [m for m in P if "#" not in m]
        ok = test[:, None] & np.isfinite(y)
        for m in main_models: ok &= np.isfinite(P[m])
        lags = int(np.ceil(h / 24)) + 5
        # planned contrasts; Holm adjustment over the contrasts within a horizon, loss and regime
        for loss in ("mse", "qlike"):
            for rname in ("all", "calm", "stress", "high_conn"):
                msk = ok & reg[rname][:, None]
                D = {m: daily(P, y, msk, m, loss, day, times) for m in {a for c in CONTRASTS for a in c}}
                ts, rows = [], []
                for a, b in CONTRASTS:
                    d = (D[a] - D[b]).dropna().to_numpy(); t = E.nw_t(d, lags)
                    rows.append(dict(h=h, loss=loss, regime=rname, model=a, against=b, mean_diff=float(d.mean()), rel=float(D[a].mean() / D[b].mean() - 1), t=float(t), p=float(2 * stats.norm.sf(abs(t)))))
                for r, q in zip(rows, E.holm([r["p"] for r in rows])): r["p_holm"] = float(q)
                con += rows
        # 2024 onwards
        for rname in ("all", "calm", "stress", "high_conn", "crisis"):
            msk = ok & later[:, None] & reg[rname][:, None]
            for m in main_models:
                e = P[m][msk] - y[msk]
                sub.append(dict(h=h, regime=rname, model=m, mse=float(np.mean(e ** 2)), qlike=float(np.mean(cm.qlike(y[msk], P[m][msk])))))
        for loss in ("mse", "qlike"):
            msk = ok & later[:, None]
            D = pd.DataFrame({m: daily(P, y, msk, m, loss, day, times) for m in main_models}).dropna()
            ms = [m for m in D if m != "HAR"]; ts = [E.nw_t((D[m] - D["HAR"]).to_numpy(), lags) for m in ms]
            ps = [2 * stats.norm.sf(abs(t)) for t in ts]
            for m, t, q in zip(ms, ts, E.holm(ps)):
                sub.append(dict(h=h, regime=f"dm_{loss}", model=m, mse=float(t), qlike=float(q)))
            keep, pv = E.mcs(D.to_numpy())
            for i, m in enumerate(D.columns):
                sub.append(dict(h=h, regime=f"mcs_{loss}", model=m, mse=float(i in keep), qlike=float(pv[i])))
        # seeds
        for m in P:
            if not m.startswith("GNN-"): continue
            e = P[m][ok] - y[ok]
            seed.append(dict(h=h, model=m, mse=float(np.mean(e ** 2)), qlike=float(np.mean(cm.qlike(y[ok], P[m][ok])))))
        print("h", h, "done", flush=True)
    pd.DataFrame(con).to_csv(cm.RES / "eval_contrast.csv", index=False)
    pd.DataFrame(sub).to_csv(cm.RES / "eval_sub2024.csv", index=False)
    pd.DataFrame(seed).to_csv(cm.RES / "eval_seed.csv", index=False)
    log = pd.DataFrame([json.loads(l) for l in open(E.GNN / "log.jsonl")])
    cost = log.groupby("variant").agg(params=("params", "first"), epochs=("epochs", "mean"), seconds=("seconds", "mean"), total_min=("seconds", lambda s: s.sum() / 60)).reset_index()
    cost.to_csv(cm.RES / "gnn_cost.csv", index=False)
    c = pd.DataFrame(con)
    print(c[c.regime.isin(["all", "stress"])].pivot_table(index=["model", "against"], columns=["loss", "regime", "h"], values="t").round(2).to_string())
    s = pd.DataFrame(sub)
    print(s[s.regime.isin(["all", "stress", "crisis"])].pivot_table(index="model", columns=["h", "regime"], values="mse").round(4).to_string())
    print(s[s.regime == "dm_mse"].pivot_table(index="model", columns="h", values="mse").round(2).to_string())
    print(s[s.regime == "mcs_mse"].pivot_table(index="model", columns="h", values="mse").to_string())
    print(cost.round(1).to_string())


if __name__ == "__main__":
    main()
