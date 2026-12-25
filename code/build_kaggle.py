"""Build the self-contained Kaggle notebook: download the Binance archive, rebuild the hourly panel and spillover networks, train the GNN variants.
Output: notebooks/SpilloverGNN_Kaggle.ipynb"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}
def wf(name): return code(f"%%writefile /kaggle/working/code/{name}\n" + (ROOT / "code" / name).read_text(encoding="utf-8"))


cells = [
    md("""
# Spillover-aware GNN: walk-forward training

Downloads the public Binance 1-minute archive (January 2021 to September 2026), rebuilds the hourly panel and the daily Diebold-Yilmaz
spillover networks, and trains eight graph variants (three seeds; horizons 1, 4, 24 hours; test years 2023 to 2026). Every finished run is saved
at once. **Settings:** Accelerator GPU (T4 or P100); Internet On. Run with Save Version, then download `gnn_results.zip` from Output.
"""),
    code("""
import os, torch
for d in ('code', 'data', 'results/gnn'): os.makedirs(f'/kaggle/working/{d}', exist_ok=True)
os.environ['CRYPTO_HIST'] = '/kaggle/working/data/hist_1m'
print('GPU:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
"""),
    wf("download_history.py"), wf("prepare_hourly.py"), wf("spillover.py"), wf("gnn.py"),
    code("!cd /kaggle/working/code && python download_history.py && python prepare_hourly.py && python spillover.py"),
    code("""
import pandas as pd, shutil
d = pd.read_parquet('/kaggle/working/data/hourly.parquet')
print('rows', len(d), '| mean lrv1 %.6f | mean y24 %.6f' % (d.lrv1.mean(), d.y24.mean()))   # local build: rows 503760
shutil.copy('/kaggle/working/results/spill_W720_p2_H24.npz', '/kaggle/working/data/')
shutil.rmtree('/kaggle/working/data/hist_1m')
"""),
    code("!cd /kaggle/working && python code/gnn.py --data data --out results/gnn"),
    code("""
shutil.make_archive('/kaggle/working/gnn_results', 'zip', '/kaggle/working/results')
print(len(os.listdir('/kaggle/working/results/gnn')), 'files')
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
(ROOT / "notebooks" / "SpilloverGNN_Kaggle.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written")
