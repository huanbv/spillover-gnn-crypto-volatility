"""Download monthly 1-minute spot klines (Jan 2021 - Sep 2026) for the ten assets from the Binance public data archive
and store one parquet file per asset in data/hist_1m/.

Since 2025 the archive reports spot timestamps in microseconds; they are converted to milliseconds.
"""
import io, sys, time, urllib.request, zipfile
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "hist_1m"
URL = "https://data.binance.vision/data/spot/monthly/klines/{s}/1m/{s}-1m-{y}-{m:02d}.zip"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "LTCUSDT", "LINKUSDT", "DOTUSDT"]
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "ignore"]
MONTHS = [(y, m) for y in range(2021, 2027) for m in range(1, 13) if (y, m) <= (2026, 9)]


def month(sym, y, m):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(URL.format(s=sym, y=y, m=m), timeout=60) as r:
                z = zipfile.ZipFile(io.BytesIO(r.read()))
            df = pd.read_csv(z.open(z.namelist()[0]), header=None, names=COLS)
            if not str(df.iloc[0, 0]).isdigit():  # some files carry a header row
                df = df.iloc[1:].astype({c: float for c in COLS})
            for c in ("open_time", "close_time"):
                t = df[c].astype("int64")
                df[c] = t.where(t < 10**14, t // 1000)  # microseconds -> milliseconds
            return df.drop(columns="ignore")
        except Exception as e:
            print(f"  retry {sym} {y}-{m:02d}: {e}", flush=True); time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"failed {sym} {y}-{m:02d}")


def main(symbols):
    OUT.mkdir(parents=True, exist_ok=True)
    for sym in symbols:
        f = OUT / f"{sym}.parquet"
        if f.exists():
            print(f"{sym}: exists", flush=True); continue
        parts = [month(sym, y, m) for y, m in MONTHS]
        df = pd.concat(parts, ignore_index=True).drop_duplicates("open_time").sort_values("open_time")
        num = ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote"]
        df[num] = df[num].astype("float64"); df["trades"] = df["trades"].astype("int64")
        df.to_parquet(f, index=False)
        span = (df.open_time.iloc[-1] - df.open_time.iloc[0]) // 60000 + 1
        print(f"{sym}: {len(df):,} candles, missing {span - len(df):,}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or SYMBOLS)
