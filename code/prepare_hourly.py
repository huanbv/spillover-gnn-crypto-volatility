"""Hourly panel for the spillover-aware GNN study, built from Binance 1-minute spot candles (January 2021 to September 2026).

Realized variance of hour t is the sum of squared five-minute log returns (in per cent) within the hour. Every feature at
origin t uses candles that closed by the end of hour t; the targets use the following 1, 4 and 24 hours.

    python prepare_hourly.py            # writes data/hourly.parquet and data/meta.json
"""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HIST = Path(os.environ.get("CRYPTO_HIST", ROOT / "data" / "hist_1m"))
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "LTCUSDT", "LINKUSDT", "DOTUSDT"]
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-10-01", tz="UTC")           # data from October 2026 onwards are not used
FLOOR_END = pd.Timestamp("2022-01-01", tz="UTC")     # floor estimated on the first year only
HORIZONS = [1, 4, 24]


def minutes(sym):
    x = pd.read_parquet(HIST / f"{sym}.parquet", columns=["open_time", "close", "quote_volume", "trades", "taker_buy_quote"])
    x["time"] = pd.to_datetime(x.open_time, unit="ms", utc=True)
    x = x.drop_duplicates("time").set_index("time").sort_index()
    x = x[(x.index >= START) & (x.index < END)]
    grid = pd.date_range(START, END - pd.Timedelta(minutes=1), freq="1min")
    x = x.reindex(grid)
    x["imputed"] = (x.close.isna() | (x.trades.fillna(0) == 0)).astype(np.int8)
    x["close"] = x.close.ffill().bfill()
    for c in ("quote_volume", "trades", "taker_buy_quote"):
        x[c] = x[c].fillna(0.0)
    return x


def roll_mean(a, m):
    c = np.concatenate([[0.0], np.cumsum(a)])
    out = np.full(len(a), np.nan); out[m - 1:] = (c[m:] - c[:-m]) / m
    return out


def fwd_mean(a, h):
    c = np.concatenate([[0.0], np.cumsum(a)])
    n = len(a); out = np.full(n, np.nan); out[:n - h] = (c[1 + h:] - c[1:n - h + 1]) / h
    return out


def asset_hours(sym):
    x = minutes(sym)
    c5 = x.close.iloc[4::5]                                # close of each five-minute bar
    r5 = 100 * np.log(c5).diff()
    r5.index = r5.index + pd.Timedelta(minutes=1)          # stamp by bar end
    hour = r5.index.floor("h") - pd.Timedelta(hours=0)
    key = (r5.index - pd.Timedelta(minutes=1)).floor("h")  # hour that contains the bar
    g = pd.DataFrame({"r": r5.values, "key": key}).dropna()
    rv = g.assign(r2=g.r ** 2).groupby("key").r2.sum()
    neg = g.assign(n=(g.r ** 2) * (g.r < 0)).groupby("key").n.sum()
    absr = g.r.abs().to_numpy()
    g["bv"] = np.concatenate([[0.0], absr[1:] * absr[:-1]])
    bv = (np.pi / 2) * (12 / 11) * g.groupby("key").bv.sum()
    ret = g.groupby("key").r.sum()
    m = x.assign(key=x.index.floor("h")).groupby("key").agg(qv=("quote_volume", "sum"), tr=("trades", "sum"), tb=("taker_buy_quote", "sum"), imp=("imputed", "mean"))
    h = pd.DataFrame({"rv": rv, "neg": neg, "bv": bv, "ret": ret}).join(m, how="outer").sort_index()
    h = h[h.index < END]
    floor = np.quantile(h.rv[(h.index < FLOOR_END) & (h.rv > 0)], 0.01)
    rvf = np.maximum(h.rv.to_numpy(), floor)
    out = pd.DataFrame(index=h.index + pd.Timedelta(hours=1))   # origin = end of hour
    out.index.name = "time"
    out["asset"] = sym
    out["lrv1"] = np.log(rvf)
    for k in (4, 24, 168):
        out[f"lrv{k}"] = np.log(roll_mean(rvf, k))
    out["neg_share"] = (h.neg / h.rv.where(h.rv > 0)).fillna(0.5).to_numpy()
    out["jump_share"] = (np.maximum(h.rv - h.bv, 0) / h.rv.where(h.rv > 0)).fillna(0.0).to_numpy()
    out["ret1"] = h.ret.to_numpy()
    out["ret24"] = roll_mean(h.ret.to_numpy(), 24) * 24
    out["absret1"] = np.abs(h.ret.to_numpy())
    out["lvol"] = np.log1p(h.qv.to_numpy())
    out["lvol_dev"] = out.lvol - roll_mean(out.lvol.to_numpy(), 168)
    out["ltrades"] = np.log1p(h.tr.to_numpy())
    out["taker_imb"] = (h.tb / h.qv.where(h.qv > 0) - 0.5).fillna(0.0).to_numpy()
    out["imputed"] = h.imp.to_numpy()
    for k in HORIZONS:
        out[f"y{k}"] = np.log(fwd_mean(rvf, k))
        out[f"impy{k}"] = fwd_mean(h.imp.to_numpy(), k)
    return out.reset_index(), float(floor)


def main():
    frames, floors = [], {}
    for s in SYMBOLS:
        f, fl = asset_hours(s); frames.append(f); floors[s] = fl
        print(s, len(f), f.time.min(), f.time.max(), flush=True)
    d = pd.concat(frames, ignore_index=True)
    tt = d.time
    d["h_sin"], d["h_cos"] = np.sin(2 * np.pi * tt.dt.hour / 24), np.cos(2 * np.pi * tt.dt.hour / 24)
    d["d_sin"], d["d_cos"] = np.sin(2 * np.pi * tt.dt.dayofweek / 7), np.cos(2 * np.pi * tt.dt.dayofweek / 7)
    d["asset"] = pd.Categorical(d.asset, categories=SYMBOLS)
    d = d.sort_values(["time", "asset"]).reset_index(drop=True)
    (ROOT / "data").mkdir(exist_ok=True)
    d.to_parquet(ROOT / "data" / "hourly.parquet", index=False)
    json.dump({"symbols": SYMBOLS, "floors": floors, "horizons": HORIZONS, "rows": len(d), "first": str(d.time.min()), "last": str(d.time.max()),
               "rv": "sum of squared five-minute log returns in per cent within the hour"}, open(ROOT / "data" / "meta.json", "w"), indent=1)
    print("rows", len(d))


if __name__ == "__main__":
    main()
