"""Behaviour of the stress gate and of the spillover-prior attention (RQ4), and result figures.

Reads the GNN outputs in results/gnn (or GNN_DIR): gate_spillgnn_h*_Y_s*.npy and model_{spillatt,spillgnn}_h*_Y_s*.pt.
Writes results/gnn_gate.csv, gnn_attention.csv, gnn_beta.csv and figures/{gate,attention,regime_ratio}.png.

    python analyze_gnn.py
"""
import os, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import common as cm
import gnn as G

GDIR = Path(os.environ.get("GNN_DIR", cm.RES / "gnn"))
FIG = cm.ROOT / "figures"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "pdf.fonttype": 42, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(FIG / f"{name}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.03); plt.close(fig); print("saved", name)


def regimes(P, tci):
    import evaluate as E
    reg, _ = E.regimes(P, P["times"], tci)
    return reg


def gates(P, tci, reg):
    rows, series = [], {}
    for h in cm.HORIZONS:
        fs = sorted(GDIR.glob(f"gate_spillgnn_h{h}_*_s*.npy"))
        if not fs: continue
        g = np.nanmean(np.stack([np.load(f) for f in fs]), 0) if len({re.search(r'_(\d{4})_', f.name).group(1) for f in fs}) == 1 else None
        acc = np.full((len(P["times"]), len(P["syms"])), np.nan); cnt = np.zeros_like(acc)
        for f in fs:
            a = np.load(f); m = np.isfinite(a); acc[m] = np.nan_to_num(acc[m]) + a[m]; cnt[m] += 1
        g = acc / np.where(cnt > 0, cnt, np.nan)
        gm = np.nanmean(g, 1); ok = np.isfinite(gm)
        mk = np.nanmean(P["X"][..., cm.NODE_FEATS.index("lrv24")], 1)
        for rname, rm in reg.items():
            m = ok & rm
            rows.append(dict(h=h, regime=rname, mean_gate=float(np.nanmean(gm[m])), n=int(m.sum())))
        rows.append(dict(h=h, regime="corr_with_tci", mean_gate=float(pd.Series(gm[ok]).corr(pd.Series(tci[ok]))), n=int(ok.sum())))
        rows.append(dict(h=h, regime="corr_with_market_lrv24", mean_gate=float(pd.Series(gm[ok]).corr(pd.Series(mk[ok]))), n=int(ok.sum())))
        for i, s in enumerate(P["syms"]):
            rows.append(dict(h=h, regime=f"asset_{s}", mean_gate=float(np.nanmean(g[ok, i])), n=int(ok.sum())))
        series[h] = pd.Series(gm, index=P["times"])
    pd.DataFrame(rows).to_csv(cm.RES / "gnn_gate.csv", index=False)
    if series:
        days = pd.to_datetime(np.load(cm.RES / "spill_W720_p2_H24.npz")["days"], utc=True)
        tz = pd.Series(np.load(cm.RES / "spill_W720_p2_H24.npz")["tci"], index=days)
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(170 / 25.4, 85 / 25.4), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1], hspace=0.12))
        for h, c in zip(series, ("#2f6f9f", "#d0702a", "#7a5bb5")):
            s = series[h].dropna().resample("D").mean(); ax.plot(s.index, s.values, lw=0.7, color=c, label=f"h = {h}")
        ax.set_ylabel("Mean gate (daily)"); ax.legend(frameon=False, ncol=3, fontsize=7.5, loc="upper left")
        t2 = tz[tz.index >= "2023-01-01"]; ax2.plot(t2.index, t2.values, color="#404040", lw=0.7)
        ax2.set_ylabel("TCI (%)")
        save(fig, "gate")


def attention(P, D):
    rows, betas, pairs = [], [], []
    for f in sorted(GDIR.glob("model_spill*_h*_*_s*.pt")):
        m = re.match(r"model_(spillatt|spillgnn)_h(\d+)_(\d{4})_s(\d+)\.pt", f.name)
        if not m: continue
        v, h, Y, s = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
        net = G.Net(len(G.FEATS), len(P["syms"]), v); net.load_state_dict(torch.load(f, map_location="cpu")); net.eval()
        betas.append(dict(variant=v, h=h, year=Y, seed=s, beta1=float(net.beta[0]), beta2=float(net.beta[1])))
        t = D["times"]; idx = np.flatnonzero((t.year == Y) & (t.hour == 12) & ~np.isnan(D["C"][:, 0, 0]))
        tr = np.flatnonzero((t.year <= Y - 2) & ~np.isnan(D["C"][:, 0, 0]) & (np.arange(len(t)) >= 192))
        mu = np.nanmean(D["X"][tr], (0, 1)); sd = np.nanstd(D["X"][tr], (0, 1)) + 1e-6
        Xs = np.nan_to_num((D["X"] - mu) / sd).astype(np.float32)
        win = idx[:, None] - np.arange(G.L - 1, -1, -1)[None, :]
        with torch.no_grad():
            x = torch.from_numpy(Xs[win]); B, Lx, N, F = x.shape
            hh = net.gru(net.inp(x.permute(0, 2, 1, 3).reshape(B * N, Lx, F)))[0][:, -1].reshape(B, N, -1)
            Wsp = torch.from_numpy(G.offdiag_rownorm(D["C"][idx]).astype(np.float32))
            A = net.adjacency(Wsp, 0, hh).numpy()
        Wn = Wsp.numpy(); off = ~np.eye(N, dtype=bool)
        cors = [np.corrcoef(A[k][off], Wn[k][off])[0, 1] for k in range(len(idx))]
        rows.append(dict(variant=v, h=h, year=Y, seed=s, corr_att_spill=float(np.nanmean(cors)), mean_abs_diff=float(np.mean(np.abs(A[:, off] - Wn[:, off]))), days=len(idx)))
        if v == "spillgnn" and h == 1: pairs.append((A[:, off].mean(0), Wn[:, off].mean(0)))
    pd.DataFrame(rows).to_csv(cm.RES / "gnn_attention.csv", index=False)
    pd.DataFrame(betas).to_csv(cm.RES / "gnn_beta.csv", index=False)
    if pairs:
        a = np.mean([p[0] for p in pairs], 0); w = np.mean([p[1] for p in pairs], 0)
        fig, ax = plt.subplots(figsize=(80 / 25.4, 70 / 25.4))
        ax.scatter(w, a, s=10, color="#2f6f9f", alpha=0.8); lo = min(a.min(), w.min()) * 0.95; hi = max(a.max(), w.max()) * 1.03; lim = [lo, hi]
        ax.plot(lim, lim, color="#8c8c8c", lw=0.6, ls=":"); ax.axvline(1 / 9, color="#c0c0c0", lw=0.5, ls="--"); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("Spillover share $\\tilde{w}_{ij}$"); ax.set_ylabel("Attention weight, first layer"); save(fig, "attention")


LAB = {"GNN-none": "No graph", "GNN-spill": "Spillover", "GNN-spillgnn": "Spillover-aware GNN"}


def graph_stats(D):
    """How far the spillover weights are from equal weights and from the correlation graph (common.graphs output)."""
    t = D["times"]; k = np.flatnonzero((t.year >= 2023) & (t.hour == 0) & ~np.isnan(D["C"][:, 0, 0]))
    W = G.offdiag_rownorm(D["C"][k]); N = W.shape[1]; off = ~np.eye(N, dtype=bool)
    R = np.clip(D["R"][k], 0, None); R[:, np.arange(N), np.arange(N)] = 0; R = R / R.sum(2, keepdims=True)
    w, r = W[:, off], R[:, off]
    out = dict(mean_w=w.mean(), sd_w_within_day=w.std(1).mean(), p5=np.percentile(w, 5), p95=np.percentile(w, 95), rel_dev_uniform=np.abs(w - 1 / (N - 1)).mean() * (N - 1),
               corr_spill_corrgraph=np.nanmean([np.corrcoef(w[i], r[i])[0, 1] for i in range(len(w))]), sd_corrgraph_within_day=r.std(1).mean(), days=len(k))
    pd.DataFrame([out]).to_csv(cm.RES / "gnn_graphstats.csv", index=False); print(out)


def regime_fig():
    s = pd.read_csv(cm.RES / "eval_summary.csv")
    ms = [m for m in ["HAR-M", "HAR-S", "LGB-own", "LGB-S", "GNN-none", "GNN-spill", "GNN-spillgnn"] if (s.model == m).any()]
    regs = [("all", "All"), ("calm", "Calm"), ("stress", "Stress"), ("high_conn", "High conn."), ("crisis", "Crisis weeks")]
    fig, axs = plt.subplots(1, 3, figsize=(170 / 25.4, 60 / 25.4), sharey=True)
    cols = plt.get_cmap("tab10")(np.arange(len(ms)))
    for ax, h in zip(axs, cm.HORIZONS):
        for k, m in enumerate(ms):
            r = [s[(s.model == m) & (s.h == h) & (s.regime == g)].mse.iloc[0] / s[(s.model == "HAR") & (s.h == h) & (s.regime == g)].mse.iloc[0] for g, _ in regs]
            ax.bar(np.arange(len(regs)) + (k - (len(ms) - 1) / 2) * 0.11, r, 0.11, color=cols[k], label=LAB.get(m, m))
        ax.axhline(1, color="#404040", lw=0.6); ax.set_xticks(range(len(regs)), [l for _, l in regs], rotation=30, fontsize=7.5); ax.set_title(f"h = {h}", fontsize=8.5)
        ax.set_ylim(0.75, 1.3)
    axs[0].set_ylabel("MSE relative to HAR"); axs[1].legend(ncol=4, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.32))
    save(fig, "regime_ratio")


if __name__ == "__main__":
    P = cm.panel(); _, _, tci = cm.graphs(P["times"])
    reg = regimes(P, tci)
    D = G.load(cm.ROOT / "data")
    graph_stats(D); gates(P, tci, reg); attention(P, D); regime_fig()
    print("ANALYZEDONE")
