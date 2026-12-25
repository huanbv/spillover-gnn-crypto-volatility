"""Figures of the paper that do not depend on GNN results (data, networks and schematics).

    python figures.py            # writes figures/*.png (300 dpi) and .pdf
"""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code"))
import common as cm

OUT = Path(os.environ.get("FIG_OUT", ROOT / "figures")); OUT.mkdir(exist_ok=True)
DPI = int(os.environ.get("FIG_DPI", 300))
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False})
SHORT = lambda s: s.replace("USDT", "")
BLUE, ORANGE, GREY, RED = "#2f6f9f", "#d0702a", "#8c8c8c", "#b5403a"


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{name}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig); print("saved", name)


def load_spill():
    z = np.load(cm.RES / "spill_W720_p2_H24.npz")
    days = pd.DatetimeIndex(pd.to_datetime(z["days"], utc=True))
    return days, z["C"].astype(float), z["tci"].astype(float), [SHORT(s) for s in z["syms"]]


def fig_tci(P):
    days, C, tci, syms = load_spill()
    lr = pd.Series(np.nanmean(P["X"][..., 0], 1), index=P["times"]).resample("D").mean()
    weeks = pd.read_csv(cm.RES / "eval_crisis_weeks.csv").iloc[:, 0].map(lambda s: pd.Timestamp(s))
    fig, ax = plt.subplots(2, 1, figsize=(170 / 25.4, 95 / 25.4), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1]))
    ax[0].plot(days, tci, color=BLUE, lw=0.8)
    ax[0].set_ylabel("Total connectedness (%)")
    ax[1].plot(lr.index, lr.values, color=GREY, lw=0.6)
    ax[1].set_ylabel("Market log RV (daily mean)")
    for a in ax:
        for Y in cm.YEARS:
            a.axvspan(pd.Timestamp(f"{Y}-01-01", tz="UTC"), pd.Timestamp(f"{Y + 1}-01-01", tz="UTC") if Y < 2026 else pd.Timestamp("2026-10-01", tz="UTC"),
                      color="#f2f2f2" if Y % 2 else "#e8eef4", zorder=0, lw=0)
        for w in weeks: a.axvspan(w, w + pd.Timedelta(days=7), color=RED, alpha=0.35, lw=0, zorder=1)
    ax[0].text(pd.Timestamp("2023-02-01", tz="UTC"), ax[0].get_ylim()[0] + 1, "test years (shaded) and crisis weeks (red)", fontsize=8, color="#404040")
    save(fig, "tci")


def fig_network():
    days, C, tci, syms = load_spill()
    N = len(syms)
    thr = np.quantile(tci, 0.8)
    panels = [("All days", np.ones(len(days), bool)), ("High connectedness (top 20% of days)", tci >= thr), ("Other days", tci < thr)]
    ang = np.linspace(0, 2 * np.pi, N, endpoint=False) + np.pi / 2
    xy = np.c_[np.cos(ang), np.sin(ang)]
    fig, axs = plt.subplots(1, 3, figsize=(170 / 25.4, 62 / 25.4))
    for ax, (title, m) in zip(axs, panels):
        M = C[m].mean(0); np.fill_diagonal(M, 0)
        to = M.sum(0) * 100; fr = M.sum(1) * 100; net = to - fr
        thr_e = np.quantile(M[M > 0], 0.85)
        for i in range(N):
            for j in range(N):
                if i != j and M[i, j] >= thr_e:      # edge from j (transmitter) to i (receiver)
                    ax.add_patch(FancyArrowPatch(xy[j], xy[i], arrowstyle="-|>", mutation_scale=6, lw=0.4 + 25 * (M[i, j] - thr_e),
                                                 color="#7f7f7f", alpha=0.75, shrinkA=9, shrinkB=9, connectionstyle="arc3,rad=0.08"))
        sc = ax.scatter(xy[:, 0], xy[:, 1], s=40 + 18 * (to - to.min()), c=net, cmap="RdBu_r", vmin=-8, vmax=8, edgecolors="#404040", linewidths=0.5, zorder=3)
        for k, s in enumerate(syms):
            ax.annotate(s, xy[k] * 1.27, ha="center", va="center", fontsize=8)
        ax.set_title(title, fontsize=8.5); ax.set_xlim(-1.55, 1.55); ax.set_ylim(-1.55, 1.55); ax.set_aspect("equal"); ax.axis("off")
    cb = fig.colorbar(sc, ax=axs, shrink=0.7, pad=0.01); cb.set_label("Net spillover, to minus from (pp)", fontsize=8); cb.ax.tick_params(labelsize=7)
    save(fig, "network")


def fig_net_year():
    days, C, tci, syms = load_spill()
    rows = {}
    for Y in range(2021, 2027):
        m = days.year == Y
        M = C[m].mean(0); np.fill_diagonal(M, 0)
        rows[Y] = (M.sum(0) - M.sum(1)) * 100
    D = pd.DataFrame(rows, index=syms)
    fig, ax = plt.subplots(figsize=(170 / 25.4, 62 / 25.4))
    w = 0.13; x = np.arange(len(syms))
    cols = plt.get_cmap("viridis")(np.linspace(0.1, 0.9, D.shape[1]))
    for k, Y in enumerate(D.columns):
        ax.bar(x + (k - (D.shape[1] - 1) / 2) * w, D[Y], w, color=cols[k], label=str(Y), edgecolor="white", lw=0.3)
    ax.axhline(0, color="#404040", lw=0.6); ax.set_xticks(x, syms); ax.set_ylabel("Net spillover (pp)")
    ax.legend(ncol=6, frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    save(fig, "net_year")


def fig_sensitivity():
    fig, ax = plt.subplots(figsize=(120 / 25.4, 55 / 25.4))
    for f, lab, c, ls in (("spill_W720_p2_H24", "W=720, p=2, H=24 (main)", BLUE, "-"), ("spill_W360_p2_H24", "W=360", ORANGE, "-"), ("spill_W1440_p2_H24", "W=1440", GREY, "-"),
                          ("spill_W720_p1_H24", "p=1", "#1f9e78", "--"), ("spill_W720_p2_H12", "H=12", RED, ":")):
        z = np.load(cm.RES / f"{f}.npz"); d = pd.to_datetime(z["days"], utc=True)
        s = pd.Series(z["tci"], index=d).rolling(7).mean()
        ax.plot(s.index, s.values, color=c, lw=0.8, ls=ls, label=lab)
    ax.set_ylabel("Total connectedness (%), 7-day mean"); ax.legend(frameon=False, fontsize=7, ncol=2)
    save(fig, "tci_sensitivity")


def fig_intraday(P):
    t = P["times"]; lr = P["X"][..., 0]
    hours = (t.hour.to_numpy() - 1) % 24          # hour that the RV covers
    df = pd.DataFrame(lr, columns=[SHORT(s) for s in P["syms"]]).assign(h=hours, wk=t.dayofweek.to_numpy() >= 5)
    fig, ax = plt.subplots(1, 2, figsize=(170 / 25.4, 58 / 25.4))
    g = df[~df.wk].groupby("h").mean(numeric_only=True).drop(columns=["wk"], errors="ignore")
    for k, c in enumerate(g.columns): ax[0].plot(g.index, g[c] - g[c].mean(), lw=0.8, color=plt.get_cmap("tab10")(k), label=c)
    ax[0].set_xlabel("Hour of day (UTC)"); ax[0].set_ylabel("Log RV minus asset mean"); ax[0].set_title("Weekdays", fontsize=8.5)
    ax[0].legend(ncol=2, fontsize=6.5, frameon=False)
    R = np.corrcoef(np.nan_to_num(lr[np.isfinite(lr).all(1)]).T)
    im = ax[1].imshow(R, cmap="Blues", vmin=0.3, vmax=1)
    ax[1].set_xticks(range(len(g.columns)), g.columns, rotation=90, fontsize=7); ax[1].set_yticks(range(len(g.columns)), g.columns, fontsize=7)
    ax[1].set_title("Correlation of hourly log RV", fontsize=8.5)
    for s in ("top", "right"): ax[1].spines[s].set_visible(True)
    fig.colorbar(im, ax=ax[1], shrink=0.8)
    save(fig, "intraday")


def box(ax, x, y, w, h, text, fc="#eef3f8", ec="#2f6f9f", fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=0.8, color="#404040"))


def fig_framework():
    fig, ax = plt.subplots(figsize=(170 / 25.4, 80 / 25.4)); ax.set_xlim(0, 20.4); ax.set_ylim(0, 8); ax.axis("off")
    fs = 6.9
    box(ax, 0.1, 5.4, 3.8, 2.2, "Binance 1-minute\nspot candles, 10 pairs,\n2021-01 to 2026-09", fs=fs)
    box(ax, 0.1, 0.6, 3.8, 2.2, "Hourly realized variance\nand node features\n(Section 3)", fs=fs)
    box(ax, 5.0, 5.4, 4.0, 2.2, "Rolling VAR and\ngeneralized FEVD,\nre-estimated daily", fs=fs)
    box(ax, 5.0, 0.6, 4.0, 2.2, "Spillover graph and\ntotal connectedness\n(Section 4)", fs=fs)
    box(ax, 10.0, 2.4, 5.0, 3.2, "Graph models:\nno graph, uniform, correlation,\nadaptive, spillover, placebo,\nspillover attention with\nstress gate (Section 5)", fc="#fbefe6", ec="#d0702a", fs=fs)
    box(ax, 15.8, 5.4, 4.5, 2.2, "Benchmarks: HAR family\nand LightGBM\n(Section 6)", fc="#f2f2f2", ec="#7f7f7f", fs=fs)
    box(ax, 15.8, 0.6, 4.5, 3.4, "Walk-forward evaluation,\n2023 to 2026:\nMSE, QLIKE, DM, MCS,\nstress regimes, crisis weeks\n(Sections 6 and 7)", fc="#f2f2f2", ec="#7f7f7f", fs=fs)
    arrow(ax, (2.0, 5.4), (2.0, 2.8)); arrow(ax, (3.9, 6.5), (5.0, 6.5)); arrow(ax, (7.0, 5.4), (7.0, 2.8))
    ax.plot([2.0, 2.0, 12.4], [0.6, 0.2, 0.2], color="#404040", lw=0.8); arrow(ax, (12.4, 0.2), (12.4, 2.4)); arrow(ax, (9.0, 2.0), (10.0, 3.4)); arrow(ax, (15.0, 3.6), (15.8, 2.6)); arrow(ax, (18.05, 5.4), (18.05, 4.0))
    save(fig, "framework")


def fig_architecture():
    fig, ax = plt.subplots(figsize=(170 / 25.4, 85 / 25.4)); ax.set_xlim(0, 20); ax.set_ylim(0, 9); ax.axis("off")
    fs = 7.2
    box(ax, 0.1, 6.0, 3.4, 2.2, "Node features\n$x_{i,t-23:t}$,\n12 per hour", fs=fs)
    box(ax, 4.2, 6.0, 3.2, 2.2, "Shared GRU\nencoder,\nstate $h_i$", fs=fs)
    box(ax, 0.1, 1.4, 3.4, 2.2, "Spillover shares\n$\\tilde{w}_{ij,t}$ (ex ante)", fs=fs)
    box(ax, 4.2, 1.4, 3.2, 2.2, "Stress features:\nTCI and\nmarket log RV", fs=fs)
    box(ax, 8.2, 3.9, 4.6, 3.2, "Attention with\nspillover prior,\n$\\alpha_{ij}\\propto\\exp(s_{ij}+\\beta\\log\\tilde{w}_{ij})$,\ntwo layers", fc="#fbefe6", ec="#d0702a", fs=fs)
    box(ax, 8.2, 0.9, 4.6, 2.2, "Stress gate $g_{i,t}$\nscales messages", fc="#fbefe6", ec="#d0702a", fs=fs)
    box(ax, 13.6, 3.9, 3.2, 3.2, "Residual update\nwith layer\nnormalization", fs=fs)
    box(ax, 17.4, 3.9, 2.5, 3.2, "Head and\nlinear HAR\nterm:\n$\\hat{y}_{i,t+h}$", fc="#f2f2f2", ec="#7f7f7f", fs=fs)
    arrow(ax, (3.5, 7.1), (4.2, 7.1)); arrow(ax, (7.4, 7.1), (8.6, 7.1)); arrow(ax, (3.5, 2.5), (8.2, 4.4)); arrow(ax, (7.4, 2.0), (8.2, 2.0))
    arrow(ax, (12.8, 5.5), (13.6, 5.5)); arrow(ax, (12.8, 2.0), (14.6, 3.9)); arrow(ax, (16.8, 5.5), (17.4, 5.5))
    ax.text(10, 0.15, "Other variants replace the attention block by fixed weights (uniform, correlation, spillover, placebo), a learned static graph (adaptive) or no messages, and drop the gate.",
            fontsize=6.8, ha="center", color="#404040")
    save(fig, "architecture")


def fig_walkforward():
    fig, ax = plt.subplots(figsize=(150 / 25.4, 45 / 25.4))
    for k, Y in enumerate(cm.YEARS):
        y = len(cm.YEARS) - k
        ax.barh(y, (Y - 1) - 2021, left=2021, color="#2f6f9f", height=0.55)
        ax.barh(y, 1, left=Y - 1, color="#e3a33b", height=0.55)
        ax.barh(y, 0.75 if Y == 2026 else 1, left=Y, color="#b5403a", height=0.55)
        ax.text(2020.9, y, f"Test {Y}", ha="right", va="center", fontsize=8)
    ax.set_yticks([]); ax.set_xlim(2020.2, 2027.1); ax.set_xticks(range(2021, 2028))
    ax.spines["left"].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2f6f9f", label="Training"), Patch(color="#e3a33b", label="Validation (early stopping)"), Patch(color="#b5403a", label="Test")],
              ncol=3, frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.25))
    save(fig, "walkforward")


if __name__ == "__main__":
    P = cm.panel()
    fig_framework(); fig_architecture(); fig_walkforward(); fig_tci(P); fig_network(); fig_net_year(); fig_sensitivity(); fig_intraday(P)
