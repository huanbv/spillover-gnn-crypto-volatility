"""Additional result figures: forecasts in the two crisis weeks with the highest market volatility, and MSE ratios to HAR by test year.

    python extra_figs.py      # writes figures/{crisis_paths,year_ratio}.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as cm
import evaluate as E

FIG = cm.ROOT / "figures"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})
SHOW = [("HAR", "HAR", "#404040", "-"), ("LGB-own", "LGB-own", "#2a9d8f", "-"), ("GNN-none", "No graph", "#d0702a", "-"), ("GNN-spillgnn", "Spillover-aware GNN", "#2f6f9f", "-")]


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(FIG / f"{name}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.03); plt.close(fig); print("saved", name)


def crisis_paths():
    Pn = cm.panel(); t = Pn["times"]
    weeks = [pd.Timestamp(x) for x in pd.read_csv(cm.RES / "eval_crisis_weeks.csv").iloc[:2, 0]]
    P = E.load_preds(1); y = Pn["Y"][1]
    fig, axs = plt.subplots(2, 1, figsize=(170 / 25.4, 100 / 25.4))
    for ax, w in zip(axs, weeks):
        m = (t >= w) & (t < w + pd.Timedelta(days=7))
        ax.plot(t[m], np.nanmean(y[m], 1), color="#b0b0b0", lw=1.6, label="Realized")
        for k, lab, c, ls in SHOW:
            ax.plot(t[m], np.nanmean(P[k][m], 1), color=c, lw=0.8, ls=ls, label=lab)
        ax.set_ylabel("Market log RV, next hour"); ax.set_title(f"Week starting {w.date()}", fontsize=8.5)
    axs[0].legend(frameon=False, ncol=5, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.35))
    fig.tight_layout(); save(fig, "crisis_paths")


def year_ratio():
    y = pd.read_csv(cm.RES / "eval_year.csv")
    ms = [("LGB-own", "LGB-own", "#2a9d8f"), ("GNN-none", "No graph", "#d0702a"), ("GNN-spill", "Spillover", "#8c564b"), ("GNN-spill_shuf", "Placebo", "#b5a642"), ("GNN-spillgnn", "Spillover-aware GNN", "#2f6f9f")]
    fig, axs = plt.subplots(1, 3, figsize=(170 / 25.4, 58 / 25.4), sharey=True)
    for ax, h in zip(axs, cm.HORIZONS):
        b = y[(y.model == "HAR") & (y.h == h)].set_index("year").mse
        for m, lab, c in ms:
            a = y[(y.model == m) & (y.h == h)].set_index("year").mse
            ax.plot(a.index, a / b, marker="o", ms=3.5, lw=0.9, color=c, label=lab)
        ax.axhline(1, color="#404040", lw=0.6); ax.set_xticks(list(cm.YEARS)); ax.set_title(f"h = {h}", fontsize=8.5)
    axs[0].set_ylabel("MSE relative to HAR"); axs[1].legend(frameon=False, ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.3))
    save(fig, "year_ratio")


if __name__ == "__main__":
    crisis_paths(); year_ratio()
