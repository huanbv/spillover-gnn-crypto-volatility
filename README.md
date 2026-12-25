# Spillover-aware graph neural networks for cross-cryptocurrency volatility forecasting

Code, settings, search records and result summaries for the paper

> Bui-Van Huan, Trinh-Anh Vu, Pham-Minh Phuong, Thanh Q. Nguyen. *Spillover-aware graph neural networks for cross-cryptocurrency volatility forecasting under systemic market stress.*

The study forecasts the hourly realized variance of ten cryptocurrencies at horizons of 1, 4 and 24 hours. Eight graph network variants share the same encoder, head and training protocol and differ only in the graph, including a network without messages and a placebo graph with permuted asset labels. Rolling HAR models and LightGBM are the benchmarks. The test period is January 2023 to September 2026.

## Contents

| Path | Content |
|---|---|
| `code/` | Data preparation, spillover networks, benchmarks, graph networks, evaluation and figures |
| `notebooks/SpilloverGNN_Kaggle.ipynb` | Self-contained notebook that rebuilds the data and trains all graph networks on a GPU |
| `data/meta.json` | Assets, horizons, number of rows and the realized-variance floor of each asset |
| `results/spill_*.npz` | Daily spillover matrices, correlations and total connectedness, for the main and alternative settings |
| `results/eval_*.csv` | Losses, Diebold-Mariano tests, model confidence sets, planned contrasts, results by year, asset and seed |
| `results/gnn_*.csv`, `results/gnn/log.jsonl` | Gate, attention, prior coefficients, training cost, and the log of all 288 training runs |
| `results/lgb_importance_*.csv`, `results/desc_stats.csv` | LightGBM feature importance and descriptive statistics |
| `figures/` | Figures of the paper (PNG and PDF) |
| `bibliometric/` | OpenAlex queries, retrieval records, concept flags of 5,239 records and concept-map files |

## Data

The one-minute spot klines are public and come from the [Binance archive](https://data.binance.vision). They are not redistributed here; `code/download_history.py` downloads them. The ten pairs are BTC, ETH, BNB, SOL, XRP, ADA, DOGE, LTC, LINK and DOT against USDT, from January 2021 to September 2026.

## Reproducing the results

Python 3.12 was used. A GPU is recommended for step 5.

```bash
pip install -r requirements.txt
cd code
python download_history.py               # 1. one-minute klines -> data/hist_1m/
python prepare_hourly.py                 # 2. hourly panel -> data/hourly.parquet
python spillover.py                      # 3. daily spillover networks -> results/
python benchmarks.py                     # 4. HAR models and LightGBM -> results/preds/
cp ../results/spill_W720_p2_H24.npz ../data/
python gnn.py --data ../data --out ../results/gnn   # 5. 288 training runs
python evaluate.py                       # 6. losses, tests and model confidence sets
python robust.py                         #    contrasts, subsample, seeds and cost
python analyze_gnn.py                    #    gate and attention
python figures.py && python extra_figs.py
```

`gnn.py` appends to `results/gnn/log.jsonl`; move the provided log away first if you retrain. The alternative spillover settings are produced with, for example, `python spillover.py 360 2 24` (window, VAR order, horizon).

Forecast arrays, trained weights and the hourly panel are not included because of their size; the steps above regenerate them. Retraining on other hardware can change the last digits.

### Model names in the result files

| Name | Model in the paper |
|---|---|
| `GNN-none` | No graph |
| `GNN-uniform`, `GNN-corr`, `GNN-adaptive` | Uniform, Correlation, Adaptive |
| `GNN-spill` | Spillover (fixed weights) |
| `GNN-spill_shuf` | Placebo (permuted asset labels) |
| `GNN-spillatt` | Spillover attention |
| `GNN-spillgnn` | Spillover-aware GNN (proposed) |

A suffix such as `#s0` marks the forecast of a single seed.

## Bibliometric records

`bibliometric/data/raw/*.meta.json` gives each OpenAlex query with its date and record count, and `bibliometric/data/processed/works.csv` lists the records with their concept flags. The raw responses can be downloaded again with `fetch_openalex.py`; counts may differ because OpenAlex is updated.

## Contact

Thanh Q. Nguyen (corresponding author), thanhnq@bvu.edu.vn
