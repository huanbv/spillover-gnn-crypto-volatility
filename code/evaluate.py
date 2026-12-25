"""Evaluation of all forecasts on the test years 2023 to September 2026.

Losses: MSE of log realized variance and QLIKE on the variance scale. Regimes are defined from information at the origin:
  high connectedness   total connectedness index at or above its 80th percentile over the previous 365 days
  market stress        market-average log RV over the last 24 hours at or above its 90th percentile over the previous 365 days
  crisis weeks         the five non-overlapping weeks in the test years with the highest realized market log RV (chosen after the fact)
Tests: Diebold-Mariano on daily cross-sectional mean loss differentials with Newey-West variance and Holm adjustment;
model confidence set (T_max, moving-block bootstrap) on daily mean losses.

    python evaluate.py        # writes results/eval_*.csv
"""
import glob, os, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import common as cm

PRED = cm.RES / "preds"
GNN = Path(os.environ.get("GNN_DIR", cm.RES / "gnn"))


def nw_t(x, lags):
    T = len(x); u = x - x.mean(); var = u @ u / T
    for k in range(1, lags + 1): var += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / T
    return x.mean() / np.sqrt(max(var, 1e-18) / T)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty(len(p)); cur = 0.0
    for i, j in enumerate(o): cur = max(cur, min(1.0, (len(p) - i) * p[j])); out[j] = cur
    return out


def mcs(L, B=2000, block=10, level=0.10, seed=0):
    rng = np.random.default_rng(seed); T, K = L.shape
    starts = rng.integers(0, T - block + 1, (B, T // block + 1))
    idx = (starts[..., None] + np.arange(block)).reshape(B, -1)[:, :T]
    Lb = L[idx].mean(1); keep = list(range(K)); pv = np.full(K, np.nan); pmax = 0.0
    while len(keep) > 1:
        Lm, Bm = L[:, keep].mean(0), Lb[:, keep]
        d, db = Lm - Lm.mean(), Bm - Bm.mean(1, keepdims=True) - (Lm - Lm.mean())
        se = np.sqrt((db ** 2).mean(0)); t, tb = d / se, (db / se).max(1)
        i = int(np.argmax(t)); p = float((tb >= t[i]).mean()); pmax = max(pmax, p); pv[keep[i]] = pmax
        if p >= level: break
        keep.pop(i)
    for k in keep: pv[k] = 1.0 if len(keep) == 1 else pmax
    return keep, pv


def load_preds(h):
    P = {}
    for f in sorted(PRED.glob(f"*_h{h}.npy")):
        P[f.name[:-len(f"_h{h}.npy")]] = np.load(f).astype(np.float64)
    runs = {}
    for f in GNN.glob(f"pred_*_h{h}_*_s*.npy"):
        m = re.match(rf"pred_(.+)_h{h}_(\d+)_s(\d+)\.npy", f.name)
        runs.setdefault(m.group(1), {}).setdefault(int(m.group(3)), []).append(np.load(f).astype(np.float64))
    for v in list(runs):                      # keep a variant only when every test year is available for each of its seeds
        runs[v] = {s: parts for s, parts in runs[v].items() if len(parts) == len(cm.YEARS)}
        if not runs[v]: del runs[v]
    for v, seeds in runs.items():
        full = [np.nanmean(np.stack(parts), 0) if len(parts) > 1 else parts[0] for parts in seeds.values()]
        # each seed file covers one test year; combine years per seed, then average seeds (ensemble)
        comb = []
        for s, parts in seeds.items():
            a = np.full_like(parts[0], np.nan)
            for p in parts: a = np.where(np.isfinite(p), p, a)
            comb.append(a)
        P[f"GNN-{v}"] = np.nanmean(np.stack(comb), 0)
        for s, a in zip(seeds, comb): P[f"GNN-{v}#s{s}"] = a
    return P


def regimes(Pn, times, tci):
    lr24 = np.nanmean(Pn["X"][..., cm.NODE_FEATS.index("lrv24")], 1)
    s_tci = pd.Series(tci, index=times); s_m = pd.Series(lr24, index=times)
    q_tci = s_tci.rolling(365 * 24, min_periods=180 * 24).quantile(0.8).shift(1)
    q_m = s_m.rolling(365 * 24, min_periods=180 * 24).quantile(0.9).shift(1)
    hc = (s_tci >= q_tci).to_numpy(); st = (s_m >= q_m).to_numpy()
    # crisis weeks: realized market log RV (target at 24 h), top five non-overlapping weeks in the test years
    y24 = np.nanmean(Pn["Y"][24], 1)
    wk = pd.Series(y24, index=times)[times.year >= 2023].rolling(24 * 7).mean().shift(-(24 * 7 - 1))
    chosen = []
    for t0, _ in wk.sort_values(ascending=False).items():
        if all(abs((t0 - c).total_seconds()) >= 7 * 86400 for c in chosen): chosen.append(t0)
        if len(chosen) == 5: break
    cr = np.zeros(len(times), bool)
    for c in chosen: cr |= (times >= c) & (times < c + pd.Timedelta(days=7))
    return dict(all=np.ones(len(times), bool), high_conn=hc, calm_conn=~hc, stress=st, calm=~st, crisis=cr), chosen


def main():
    Pn = cm.panel(); times = Pn["times"]; C, R, tci = cm.graphs(times)
    reg, crisis_weeks = regimes(Pn, times, tci)
    test = np.asarray(times.year >= 2023)
    pd.Series([str(c) for c in crisis_weeks]).to_csv(cm.RES / "eval_crisis_weeks.csv", index=False)
    rows, dm_rows, mcs_rows, asset_rows, year_rows = [], [], [], [], []
    for h in cm.HORIZONS:
        y = Pn["Y"][h]; P = load_preds(h)
        main_models = [m for m in P if "#" not in m]
        common_ok = test[:, None] & np.isfinite(y)
        for m in main_models: common_ok &= np.isfinite(P[m])
        day = times.floor("D")
        for rname, rmask in reg.items():
            msk = common_ok & rmask[:, None]
            for m in P:
                ok = msk & np.isfinite(P[m])
                if not ok.any(): continue
                e = P[m][ok] - y[ok]
                rows.append(dict(h=h, regime=rname, model=m, n=int(ok.sum()), mse=float(np.mean(e ** 2)), mae=float(np.mean(np.abs(e))), qlike=float(np.mean(cm.qlike(y[ok], P[m][ok])))))
        # yearly and per-asset MSE on the common sample
        for m in main_models:
            for Y in cm.YEARS:
                ok = common_ok & np.asarray(times.year == Y)[:, None]
                year_rows.append(dict(h=h, model=m, year=Y, mse=float(np.mean((P[m][ok] - y[ok]) ** 2)), qlike=float(np.mean(cm.qlike(y[ok], P[m][ok])))))
            for i, s in enumerate(Pn["syms"]):
                ok = common_ok[:, i]
                asset_rows.append(dict(h=h, model=m, asset=s, mse=float(np.mean((P[m][ok, i] - y[ok, i]) ** 2)), qlike=float(np.mean(cm.qlike(y[ok, i], P[m][ok, i])))))
        # daily mean losses on the common sample for DM and MCS
        for loss in ("mse", "qlike"):
            for rname in ("all", "stress", "high_conn", "calm"):
                msk = common_ok & reg[rname][:, None]
                dl = {}
                for m in main_models:
                    lmat = np.where(msk, (P[m] - y) ** 2 if loss == "mse" else cm.qlike(np.where(msk, y, 0), np.where(msk, P[m], 0)), np.nan)
                    dl[m] = pd.Series(np.nanmean(lmat, 1), index=times)[msk.any(1)].groupby(day[msk.any(1)]).mean()
                D = pd.DataFrame(dl).dropna()
                if len(D) < 30: continue
                lags = int(np.ceil(h / 24)) + 5
                refs = ["HAR"] + (["GNN-spillgnn"] if "GNN-spillgnn" in D else [])
                for ref in refs:
                    ms = [m for m in D if m != ref]; ts = [nw_t((D[m] - D[ref]).to_numpy(), lags) for m in ms]
                    ps = [2 * stats.norm.sf(abs(t)) for t in ts]; ph = holm(ps)
                    dm_rows += [dict(h=h, loss=loss, regime=rname, reference=ref, model=m, mean_diff=float((D[m] - D[ref]).mean()), t=float(t), p=float(p), p_holm=float(q)) for m, t, p, q in zip(ms, ts, ps, ph)]
                keep, pv = mcs(D.to_numpy())
                mcs_rows += [dict(h=h, loss=loss, regime=rname, model=m, in_mcs=i in keep, p_mcs=float(pv[i]), mean_loss=float(D[m].mean()), days=len(D)) for i, m in enumerate(D.columns)]
        print(f"h={h} done: {len(main_models)} models", flush=True)
    for name, r in (("summary", rows), ("dm", dm_rows), ("mcs", mcs_rows), ("asset", asset_rows), ("year", year_rows)):
        pd.DataFrame(r).to_csv(cm.RES / f"eval_{name}.csv", index=False)
    s = pd.DataFrame(rows)
    print(s[(s.regime.isin(["all", "stress", "crisis"])) & ~s.model.str.contains("#")].pivot_table(index="model", columns=["h", "regime"], values="mse").round(4).to_string())
    print("regime shares (test):", {k: round(float(v[test].mean()), 3) for k, v in reg.items()}, "crisis weeks:", [str(c.date()) for c in crisis_weeks])


if __name__ == "__main__":
    main()
