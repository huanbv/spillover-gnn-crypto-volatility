"""Rolling volatility-spillover networks (Diebold and Yilmaz, 2012) for the ten assets, estimated once a day from information up to that day.

At 00:00 UTC of each day, a VAR(p) is fitted to the last W hours of log hourly realized variance, after removing each asset's
hour-of-day mean within the window. The generalized forecast-error variance decomposition at horizon H gives the share of asset i's
forecast-error variance due to shocks in asset j; rows are normalized to one. The matrix applies to the 24 origins of that day.

    python spillover.py                 # W=720, p=2, H=24 (main); writes results/spill_W720.npz
    python spillover.py 360 2 24        # sensitivity
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def var_ols(Y, p):
    T, N = Y.shape
    X = np.hstack([np.ones((T - p, 1))] + [Y[p - k - 1:T - k - 1] for k in range(p)])
    B, *_ = np.linalg.lstsq(X, Y[p:], rcond=None)
    E = Y[p:] - X @ B
    S = E.T @ E / (T - p - X.shape[1])
    A = [B[1 + k * N:1 + (k + 1) * N].T for k in range(p)]
    return A, S


def gfevd(A, S, H):
    N = S.shape[0]; p = len(A)
    Psi = [np.eye(N)]
    for h in range(1, H):
        Psi.append(sum(A[k] @ Psi[h - k - 1] for k in range(min(p, h))))
    num = np.zeros((N, N)); den = np.zeros(N)
    sd = np.diag(S)
    for P in Psi:
        PS = P @ S
        num += PS ** 2 / sd[None, :]
        den += np.einsum("ij,jk,ik->i", P, S, P)
    th = num / den[:, None]
    return th / th.sum(1, keepdims=True)


def main(W=720, p=2, H=24):
    d = pd.read_parquet(ROOT / "data" / "hourly.parquet", columns=["time", "asset", "lrv1"])
    Y = d.pivot(index="time", columns="asset", values="lrv1").sort_index()
    syms = list(Y.columns)
    hours = Y.index.hour.to_numpy()
    days = pd.date_range(Y.index.min().ceil("D") + pd.Timedelta(hours=W), Y.index.max(), freq="D")
    C, R, tci, keep = [], [], [], []
    vals = Y.to_numpy()
    pos = Y.index.get_indexer(days)
    for t, i in zip(days, pos):
        if i < W: continue
        win = vals[i - W + 1:i + 1].copy(); hw = hours[i - W + 1:i + 1]
        if np.isnan(win).any(): win = pd.DataFrame(win).ffill().bfill().to_numpy()
        for hh in range(24):
            m = hw == hh; win[m] -= win[m].mean(0)
        A, S = var_ols(win, p)
        th = gfevd(A, S, H)
        C.append(th); R.append(np.corrcoef(win.T)); keep.append(t)
        tci.append(100 * (th.sum() - np.trace(th)) / th.shape[0])
    C, R = np.array(C), np.array(R)
    out = ROOT / "results" / f"spill_W{W}_p{p}_H{H}.npz"
    np.savez_compressed(out, days=np.array([str(x) for x in keep]), C=C.astype(np.float32), R=R.astype(np.float32), tci=np.array(tci, np.float32), syms=np.array(syms))
    s = pd.Series(tci, index=keep)
    print(out.name, len(keep), "days | TCI mean %.1f min %.1f max %.1f" % (s.mean(), s.min(), s.max()))
    print("top TCI days:", s.nlargest(8).round(1).to_dict())
    to = C.sum(1) - np.diagonal(C, axis1=1, axis2=2); fr = C.sum(2) - np.diagonal(C, axis1=1, axis2=2)
    print("mean net transmitter (to - from):", dict(zip(syms, np.round((to - fr).mean(0) * 100, 1))))


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]] or [720, 2, 24]
    main(*a)
