"""Graph neural networks for cross-cryptocurrency volatility forecasting, trained on the walk-forward folds.

Every variant shares the same encoder, head and training protocol and differs only in the graph used for message passing:
  none          no message passing (recurrent baseline with the same capacity)
  uniform       equal weights on all other assets
  corr          rolling correlation of log RV (positive part), row-normalized off the diagonal
  adaptive      static graph learned from node embeddings (in the spirit of Graph WaveNet)
  spill         rolling Diebold-Yilmaz spillover shares, row-normalized off the diagonal (fixed weights)
  spill_shuf    the same matrices with asset labels permuted at random (placebo)
  spillatt      attention over neighbours with the spillover share as a prior bias, no stress gate
  spillgnn      proposed: spillover-prior attention with a stress gate driven by connectedness and market volatility
All graphs at origin t use information available at t only.

    python gnn.py --data DIR --out DIR [--variants a,b] [--seeds 0,1,2] [--horizons 1,4,24] [--years 2023,...]
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

FEATS = ["lrv1", "lrv4", "lrv24", "lrv168", "neg_share", "jump_share", "ret1", "ret24", "absret1", "lvol_dev", "ltrades", "taker_imb"]
CAL = ["h_sin", "h_cos", "d_sin", "d_cos"]
VARIANTS = ["none", "uniform", "corr", "adaptive", "spill", "spill_shuf", "spillatt", "spillgnn"]
L = 24


def load(data_dir, W=720):
    d = pd.read_parquet(Path(data_dir) / "hourly.parquet")
    syms = list(d.asset.cat.categories); times = pd.DatetimeIndex(sorted(d.time.unique()))
    P = lambda c: d.pivot(index="time", columns="asset", values=c).reindex(times)[syms].to_numpy(np.float32)
    X = np.stack([P(c) for c in FEATS], -1)
    cal = d.drop_duplicates("time").set_index("time").reindex(times)[CAL].to_numpy(np.float32)
    Y = {h: P(f"y{h}") for h in (1, 4, 24)}
    z = np.load(Path(data_dir) / f"spill_W{W}_p2_H24.npz")
    days = pd.DatetimeIndex(pd.to_datetime(z["days"], utc=True))
    k = days.searchsorted(times.floor("D"), side="right") - 1
    ok = k >= 0
    N = len(syms)
    C = np.full((len(times), N, N), np.nan, np.float32); R = C.copy(); tci = np.full(len(times), np.nan, np.float32)
    C[ok], R[ok], tci[ok] = z["C"][k[ok]], z["R"][k[ok]], z["tci"][k[ok]]
    return dict(times=times, syms=syms, X=X, cal=cal, Y=Y, C=C, R=R, tci=tci)


def offdiag_rownorm(M):
    M = M.copy(); i = np.arange(M.shape[-1]); M[..., i, i] = 0
    return M / np.maximum(M.sum(-1, keepdims=True), 1e-12)


class Net(nn.Module):
    def __init__(self, F, N, variant, hid=64, layers=2, emb=8):
        super().__init__()
        self.variant, self.N = variant, N
        self.inp = nn.Linear(F, hid)
        self.gru = nn.GRU(hid, hid, batch_first=True)
        self.node_emb = nn.Embedding(N, emb)
        self.msg = nn.ModuleList([nn.Linear(hid, hid) for _ in range(layers)])
        self.self_ = nn.ModuleList([nn.Linear(hid, hid) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(hid) for _ in range(layers)])
        if variant == "adaptive":
            self.e1 = nn.Parameter(torch.randn(N, 10) * 0.1); self.e2 = nn.Parameter(torch.randn(N, 10) * 0.1)
        if variant in ("spillatt", "spillgnn"):
            self.q = nn.ModuleList([nn.Linear(hid, 16) for _ in range(layers)]); self.k = nn.ModuleList([nn.Linear(hid, 16) for _ in range(layers)])
            self.beta = nn.Parameter(torch.ones(layers))
        if variant == "spillgnn":
            self.gate = nn.Sequential(nn.Linear(4 + emb, 16), nn.Tanh(), nn.Linear(16, 1))
        self.head = nn.Sequential(nn.Linear(hid + emb + len(CAL), hid), nn.GELU(), nn.Linear(hid, 1))
        self.har = nn.Linear(3, 1)                         # linear persistence term shared by all variants

    def adjacency(self, A, layer, h):
        B, N, _ = h.shape
        if self.variant == "none": return None
        if self.variant == "adaptive":
            M = torch.relu(self.e1 @ self.e2.T); M = M - 1e9 * torch.eye(N, device=h.device)
            return torch.softmax(M, -1).expand(B, N, N)
        if self.variant in ("spillatt", "spillgnn"):
            s = (self.q[layer](h) @ self.k[layer](h).transpose(1, 2)) / 4.0
            s = s + self.beta[layer] * torch.log(A + 1e-4)
            s = s - 1e9 * torch.eye(N, device=h.device)
            return torch.softmax(s, -1)
        return A                                            # uniform, corr, spill, spill_shuf: given weights

    def forward(self, x, cal, A, stress, har):
        B, Lx, N, F = x.shape
        h = self.gru(self.inp(x.permute(0, 2, 1, 3).reshape(B * N, Lx, F)))[0][:, -1].reshape(B, N, -1)
        e = self.node_emb.weight.expand(B, N, -1)
        g = torch.sigmoid(self.gate(torch.cat([stress[:, None, :].expand(B, N, -1), e], -1))) if self.variant == "spillgnn" else 1.0
        for l in range(len(self.msg)):
            Al = self.adjacency(A, l, h)
            m = torch.zeros_like(h) if Al is None else Al @ self.msg[l](h)
            h = self.norm[l](h + torch.relu(self.self_[l](h) + g * m))
        out = self.head(torch.cat([h, e, cal[:, None, :].expand(B, N, -1)], -1)).squeeze(-1)
        return out + self.har(har).squeeze(-1), (g if torch.is_tensor(g) else None)


def graph_for(D, variant, idx, perm):
    C, R = D["C"][idx], D["R"][idx]
    N = C.shape[-1]
    if variant == "uniform": return offdiag_rownorm(np.ones_like(C))
    if variant == "corr": return offdiag_rownorm(np.clip(R, 0, None))
    if variant == "spill_shuf": return offdiag_rownorm(C[:, perm][:, :, perm])
    return offdiag_rownorm(C)                                # spill, spillatt, spillgnn (prior); ignored by none/adaptive


def stress_feats(D, idx, mu, sd):
    lr = D["X"][idx][..., [0, 2, 3]]                         # lrv1, lrv24, lrv168
    m = np.nanmean(lr, 1)                                    # market averages
    s = np.stack([D["tci"][idx] / 100.0, m[:, 0], m[:, 1], m[:, 1] - m[:, 2]], -1)
    return (s - mu) / sd


def run(D, h, Y, variant, seed, out, dev, epochs=40, patience=5, bs=256):
    tag = f"{variant}_h{h}_{Y}_s{seed}"
    f = Path(out) / f"pred_{tag}.npy"
    if f.exists(): return
    torch.manual_seed(seed); np.random.seed(seed)
    t = D["times"]; yr = t.year; y = D["Y"][h]
    ok_graph = ~np.isnan(D["C"][:, 0, 0]); ok_hist = np.arange(len(t)) >= L + 168
    ok_y = np.isfinite(y).all(1)
    v0, t0 = pd.Timestamp(f"{Y - 1}-01-01", tz="UTC"), pd.Timestamp(f"{Y}-01-01", tz="UTC")
    known = lambda c: np.asarray(t + pd.Timedelta(hours=h) <= c)
    tr = np.flatnonzero((yr <= Y - 2) & ok_graph & ok_hist & ok_y & known(v0))
    va = np.flatnonzero((yr == Y - 1) & ok_graph & ok_hist & ok_y & known(t0))
    te = np.flatnonzero((yr == Y) & ok_graph & ok_hist)
    Xn = D["X"]
    mu = np.nanmean(Xn[tr], (0, 1)); sd = np.nanstd(Xn[tr], (0, 1)) + 1e-6
    Xs = np.nan_to_num((Xn - mu) / sd).astype(np.float32)
    s_all = stress_feats(D, tr, 0, 1); smu, ssd = np.nanmean(s_all, 0), np.nanstd(s_all, 0) + 1e-6
    perm = np.random.RandomState(1000 + seed).permutation(Xn.shape[1])
    net = Net(Xs.shape[-1], Xs.shape[1], variant).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)

    def batch(idx):
        win = idx[:, None] - np.arange(L - 1, -1, -1)[None, :]
        x = torch.from_numpy(Xs[win]).to(dev)
        cal = torch.from_numpy(D["cal"][idx]).to(dev)
        A = torch.from_numpy(graph_for(D, variant, idx, perm).astype(np.float32)).to(dev)
        st = torch.from_numpy(np.nan_to_num(stress_feats(D, idx, smu, ssd)).astype(np.float32)).to(dev)
        har = torch.from_numpy(np.nan_to_num(Xn[idx][..., [0, 2, 3]]).astype(np.float32)).to(dev)
        return x, cal, A, st, har

    def predict(idx):
        net.eval(); out_, gates = [], []
        with torch.no_grad():
            for i in range(0, len(idx), 512):
                p, g = net(*batch(idx[i:i + 512])); out_.append(p.cpu().numpy())
                if g is not None: gates.append(g.squeeze(-1).cpu().numpy())
        return np.concatenate(out_), (np.concatenate(gates) if gates else None)

    best, bad, best_state, t_start = 1e9, 0, None, time.time()
    for ep in range(epochs):
        net.train(); rng = np.random.permutation(tr)
        for i in range(0, len(rng), bs):
            idx = rng[i:i + bs]
            p, _ = net(*batch(idx))
            loss = ((p - torch.from_numpy(y[idx]).to(dev)) ** 2).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        pv, _ = predict(va); vl = float(np.mean((pv - y[va]) ** 2))
        if vl < best - 1e-5: best, bad, best_state = vl, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(best_state)
    pt, gt = predict(te)
    pred = np.full(y.shape, np.nan, np.float32); pred[te] = pt
    np.save(f, pred)
    if gt is not None:
        gate = np.full(y.shape, np.nan, np.float32); gate[te] = gt; np.save(Path(out) / f"gate_{tag}.npy", gate)
    if variant in ("spillatt", "spillgnn", "adaptive"):
        torch.save(net.state_dict(), Path(out) / f"model_{tag}.pt")
    rec = dict(variant=variant, h=h, year=Y, seed=seed, val_mse=best, epochs=ep + 1, n_train=len(tr), n_val=len(va), n_test=len(te), seconds=round(time.time() - t_start, 1),
               test_mse=float(np.nanmean((pt - y[te]) ** 2)), params=sum(p.numel() for p in net.parameters()))
    with open(Path(out) / "log.jsonl", "a") as fh: fh.write(json.dumps(rec) + "\n")
    print(rec, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results/gnn")
    ap.add_argument("--variants", default=",".join(VARIANTS)); ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--horizons", default="1,4,24"); ap.add_argument("--years", default="2023,2024,2025,2026")
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu": torch.set_num_threads(int(os.environ.get("TORCH_THREADS", os.cpu_count() or 4)))
    D = load(a.data)
    for s in [int(x) for x in a.seeds.split(",")]:
        for h in [int(x) for x in a.horizons.split(",")]:
            for Y in [int(x) for x in a.years.split(",")]:
                for v in a.variants.split(","):
                    run(D, h, Y, v, s, a.out, dev, epochs=a.epochs)
    print("GNNDONE")
