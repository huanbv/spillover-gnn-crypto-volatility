"""Shared panel, folds and graphs. Arrays are [T, N] or [T, N, F] on the hourly origin grid; graphs are aligned so that the matrix
estimated at 00:00 UTC of a day is used for the 24 origins of that day (information up to the estimation time only)."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
HORIZONS = (1, 4, 24)
YEARS = (2023, 2024, 2025, 2026)
NODE_FEATS = ["lrv1", "lrv4", "lrv24", "lrv168", "neg_share", "jump_share", "ret1", "ret24", "absret1", "lvol_dev", "ltrades", "taker_imb"]
CAL_FEATS = ["h_sin", "h_cos", "d_sin", "d_cos"]


def panel():
    d = pd.read_parquet(ROOT / "data" / "hourly.parquet")
    syms = list(d.asset.cat.categories)
    times = pd.DatetimeIndex(sorted(d.time.unique()))
    def P(c):
        return d.pivot(index="time", columns="asset", values=c).reindex(times)[syms].to_numpy(np.float64)
    X = np.stack([P(c) for c in NODE_FEATS], -1)
    cal = d.drop_duplicates("time").set_index("time").reindex(times)[CAL_FEATS].to_numpy(np.float64)
    Y = {h: P(f"y{h}") for h in HORIZONS}
    IMP = {h: P(f"impy{h}") for h in HORIZONS}
    return dict(times=times, syms=syms, X=X, cal=cal, Y=Y, IMP=IMP)


def graphs(times, W=720, p=2, H=24):
    z = np.load(RES / f"spill_W{W}_p{p}_H{H}.npz")
    days = pd.DatetimeIndex(pd.to_datetime(z["days"], utc=True))
    k = days.searchsorted(times.floor("D"), side="right") - 1      # last estimation day at or before the origin's day
    ok = k >= 0
    N = z["C"].shape[1]
    C = np.full((len(times), N, N), np.nan, np.float32); R = C.copy(); tci = np.full(len(times), np.nan, np.float32)
    C[ok], R[ok], tci[ok] = z["C"][k[ok]], z["R"][k[ok]], z["tci"][k[ok]]
    return C, R, tci


def offdiag_rownorm(M):
    """Weights w_ij = M_ij / sum_{k != i} M_ik for j != i, zero on the diagonal."""
    M = np.array(M, np.float64, copy=True)
    idx = np.arange(M.shape[-1]); M[..., idx, idx] = 0.0
    return M / np.maximum(M.sum(-1, keepdims=True), 1e-12)


def split(times, Y):
    """Walk-forward: for test year Y, train on origins up to the end of Y-2 and validate on Y-1 (early stopping, selection)."""
    yr = times.year
    return dict(train=(yr <= Y - 2), val=(yr == Y - 1), test=(yr == Y))


def target_known(times, h, t0):
    """Origins whose h-hour target is fully realized by time t0."""
    return times + pd.Timedelta(hours=h) <= t0


def qlike(y_log, f_log):
    """QLIKE on the variance scale for log forecasts: v/f - log(v/f) - 1."""
    r = np.exp(y_log - f_log)
    return r - np.log(r) - 1
