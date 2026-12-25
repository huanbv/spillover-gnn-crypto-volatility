"""CPU benchmarks: rolling HAR-type regressions per asset and pooled LightGBM, on the walk-forward folds.

HAR-type models are re-estimated every day at 00:00 UTC on the last 365 days of origins whose targets are already realized,
and applied to the 24 origins of that day. Cross-asset regressors use only information available at the origin.
  HAR      own log RV at 1, 24 and 168 hours, with two intraday harmonics and a weekly harmonic
  HAR-M    HAR plus the equal-weight market average of log RV at 1 and 24 hours
  HAR-C    HAR plus neighbour averages weighted by the rolling correlation of log RV (positive part)
  HAR-S    HAR plus neighbour averages weighted by the rolling Diebold-Yilmaz spillover shares
LightGBM is pooled over assets, fitted on each training period with early stopping on the validation year:
  LGB-own  own-asset features and calendar
  LGB-S    plus market averages, spillover-weighted neighbour features and the total connectedness index

    python benchmarks.py                # writes results/preds/<model>_h<h>.npy (T x N, NaN outside the test years)
"""
import os, sys
import numpy as np
import pandas as pd
import common as cm

OUT = cm.RES / "preds"; OUT.mkdir(parents=True, exist_ok=True)
WIN = 365 * 24


def neighbour(W, V):
    """sum_j w_ij v_j for each origin; W is [T,N,N], V is [T,N]."""
    return np.einsum("tij,tj->ti", W, np.nan_to_num(V))


def design(P, C, R):
    X = P["X"]; f = {k: X[..., cm.NODE_FEATS.index(k)] for k in ("lrv1", "lrv24", "lrv168")}
    Ws = cm.offdiag_rownorm(np.nan_to_num(C)); Wc = cm.offdiag_rownorm(np.clip(np.nan_to_num(R), 0, None))
    T, N = f["lrv1"].shape
    mk = {k: np.repeat(np.nanmean(f[k], 1, keepdims=True), N, 1) for k in ("lrv1", "lrv24")}
    cal = P["cal"]; hr = np.arctan2(cal[:, 0], cal[:, 1])           # intraday and weekly seasonality, shared by all HAR-type models
    seas = [np.repeat(v[:, None], N, 1) for v in (cal[:, 0], cal[:, 1], np.sin(2 * hr), np.cos(2 * hr), cal[:, 2], cal[:, 3])]
    own = [f["lrv1"], f["lrv24"], f["lrv168"]] + seas
    spec = {"HAR": own,
            "HAR-M": own + [mk["lrv1"], mk["lrv24"]],
            "HAR-C": own + [neighbour(Wc, f[k]) for k in ("lrv1", "lrv24", "lrv168")],
            "HAR-S": own + [neighbour(Ws, f[k]) for k in ("lrv1", "lrv24", "lrv168")]}
    graph_ok = ~np.isnan(C[:, 0, 0])
    return spec, graph_ok


def rolling_har(Z, y, times, h, start):
    """Z: [T,K] regressors for one asset, y: [T] target. Returns daily-refitted forecasts for origins from `start` on."""
    T, K = Z.shape
    Z1 = np.hstack([np.ones((T, 1)), Z])
    ok = np.isfinite(Z1).all(1) & np.isfinite(y)
    Zc = np.where(ok[:, None], Z1, 0.0); yc = np.where(ok, y, 0.0)
    SZZ = np.concatenate([np.zeros((1, K + 1, K + 1)), np.cumsum(Zc[:, :, None] * Zc[:, None, :], 0)])
    SZy = np.concatenate([np.zeros((1, K + 1)), np.cumsum(Zc * yc[:, None], 0)])
    SN = np.concatenate([[0], np.cumsum(ok)])
    pred = np.full(T, np.nan)
    days = np.flatnonzero((times.hour == 0) & (times >= start))
    for e in days:
        hi = e - h + 1                     # rows s <= e - h have realized targets at time e
        lo = max(0, hi - WIN)
        if SN[hi] - SN[lo] < 24 * 60: continue
        A = SZZ[hi] - SZZ[lo]; b = SZy[hi] - SZy[lo]
        beta = np.linalg.solve(A + 1e-8 * np.eye(K + 1), b)
        sl = slice(e, min(e + 24, T))
        pred[sl] = Z1[sl] @ beta
    return pred


def lgb_features(P, C, tci, use_cross):
    X = P["X"]; T, N, F = X.shape
    parts = [X, np.repeat(P["cal"][:, None, :], N, 1), np.repeat(np.arange(N)[None, :, None], T, 0).astype(float)]
    names = cm.NODE_FEATS + cm.CAL_FEATS + ["asset_id"]
    if use_cross:
        Ws = cm.offdiag_rownorm(np.nan_to_num(C))
        for k in ("lrv1", "lrv24", "lrv168", "ret1", "absret1"):
            v = X[..., cm.NODE_FEATS.index(k)]
            parts += [np.repeat(np.nanmean(v, 1, keepdims=True), N, 1)[..., None], neighbour(Ws, v)[..., None]]
            names += [f"mkt_{k}", f"spill_{k}"]
        parts.append(np.repeat(tci[:, None, None], N, 1)); names.append("tci")
    return np.concatenate(parts, -1), names


def run_lgb(P, C, tci, h, name, use_cross):
    import lightgbm as lgb
    Fz, names = lgb_features(P, C, tci, use_cross)
    T, N, K = Fz.shape
    y = P["Y"][h]; times = P["times"]
    pred = np.full((T, N), np.nan); imp = {}
    graph_ok = ~np.isnan(C[:, 0, 0])
    for Yr in cm.YEARS:
        s = cm.split(times, Yr)
        v0 = times[s["val"]].min(); t0 = times[s["test"]].min()
        tr = s["train"] & graph_ok & np.asarray(cm.target_known(times, h, v0))
        va = s["val"] & np.asarray(cm.target_known(times, h, t0))
        def rows(m):
            Xm = Fz[m].reshape(-1, K); ym = y[m].reshape(-1); ok = np.isfinite(ym) & np.isfinite(Xm[:, :len(cm.NODE_FEATS)]).all(1)
            return Xm[ok], ym[ok]
        Xtr, ytr = rows(tr); Xva, yva = rows(va)
        params = dict(objective="regression", learning_rate=0.03, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                      lambda_l2=1.0, verbose=-1, seed=0, num_threads=int(os.environ.get("NT", 8)))
        dtr = lgb.Dataset(Xtr, ytr, feature_name=names); dva = lgb.Dataset(Xva, yva, reference=dtr)
        m = lgb.train(params, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
        te = s["test"]
        pred[te] = m.predict(Fz[te].reshape(-1, K), num_iteration=m.best_iteration).reshape(-1, N)
        imp[Yr] = dict(zip(names, m.feature_importance("gain").tolist())); imp[Yr]["best_iter"] = m.best_iteration
        print(f"  {name} h={h} {Yr}: train {len(ytr)} val {len(yva)} iters {m.best_iteration}", flush=True)
    np.save(OUT / f"{name}_h{h}.npy", pred.astype(np.float32))
    pd.DataFrame(imp).to_csv(cm.RES / f"lgb_importance_{name}_h{h}.csv")


def main():
    P = cm.panel(); C, R, tci = cm.graphs(P["times"])
    np.save(cm.RES / "times.npy", P["times"].astype("int64").to_numpy())
    spec, graph_ok = design(P, C, R)
    start = pd.Timestamp("2023-01-01", tz="UTC")
    test = P["times"] >= start
    for h in cm.HORIZONS:
        y = P["Y"][h]
        for name, regs in spec.items():
            pred = np.full(y.shape, np.nan)
            for i in range(y.shape[1]):
                Z = np.stack([r[:, i] for r in regs], 1)
                if name in ("HAR-C", "HAR-S"): Z[~graph_ok] = np.nan
                pred[:, i] = rolling_har(Z, y[:, i], P["times"], h, start)
            pred[~test] = np.nan
            np.save(OUT / f"{name}_h{h}.npy", pred.astype(np.float32))
            m = test[:, None] & np.isfinite(pred) & np.isfinite(y)
            print(f"{name} h={h}: MSE {np.mean((pred[m] - y[m]) ** 2):.4f} QLIKE {np.mean(cm.qlike(y[m], pred[m])):.4f}", flush=True)
        if "--no-lgb" not in sys.argv:
            run_lgb(P, C, tci, h, "LGB-own", False)
            run_lgb(P, C, tci, h, "LGB-S", True)
    print("BENCHDONE")


if __name__ == "__main__":
    main()
