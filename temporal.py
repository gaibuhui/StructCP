"""Chronological Elliptic replay. Point --root to the raw transaction CSV directory.
All transactions consume slots unless --known-only is specified.
Requires pandas and xgboost in addition to the main dependencies.
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from xgboost import XGBClassifier
from graph import train, adjacency
from hypergraph import KNNHypergraph, hypergraph_propagation
from run_structcp import inputs
from review import features
from structcp_policy import policy


class IndexHypergraph(KNNHypergraph):
    def __init__(self, idx: np.ndarray):
        self.k = int(idx.shape[1] - 1)
        self.num_v = int(idx.shape[0])
        self.num_e = int(idx.shape[0])
        self.knn_idx = torch.from_numpy(idx.astype(np.int64))
        rows = torch.from_numpy(idx.reshape(-1).astype(np.int64))
        cols = torch.arange(self.num_v).repeat_interleave(idx.shape[1])
        self._inc_idx = torch.stack([rows, cols])
        self._nnz = self._inc_idx.shape[1]
        self._device = torch.device("cpu")
        self._build()


def run(root, device, known_only):
    data = pd.read_csv(
        root / "elliptic_txs_features.csv", header=None, usecols=range(95)
    )
    lab = pd.read_csv(root / "elliptic_txs_classes.csv")
    assert np.array_equal(data[0], lab.txId)
    time = data[1].to_numpy()
    y = lab["class"].map({"1": 1, "2": 0, "unknown": -1}).to_numpy()
    ix = pd.Index(data[0])
    ed = pd.read_csv(root / "elliptic_txs_edgelist.csv")
    i = ix.get_indexer(ed.txId1)
    j = ix.get_indexer(ed.txId2)
    assert i.min() >= 0 and j.min() >= 0 and (time[i] == time[j]).all()
    X = data.iloc[:, 2:].to_numpy(dtype="f")

    def batch(end, step):
        keep = ((time <= end) | (time == step)) & ((y >= 0) if known_only else True)
        ids = np.flatnonzero(keep)
        m = keep[i] & keep[j]
        e = np.searchsorted(ids, np.stack([i[m], j[m]]))
        return (
            SimpleNamespace(
                x=torch.from_numpy(X[ids]),
                edge_index=torch.from_numpy(np.unique(np.hstack([e, e[::-1]]), axis=1)),
            ),
            y[ids],
            time[ids],
        )

    rows = []
    for period, train_end, end, last, seed in [
        ("early", 14, 24, 34, 508322),
        ("time", 24, 34, 49, 508321),
    ]:
        g, source, ts = batch(end, 0)
        tr = np.flatnonzero((ts <= train_end) & (source >= 0))
        val = np.flatnonzero((ts > train_end) & (ts <= end - 6) & (source >= 0))
        model, ep = train(g.x.to(device), adjacency(g, device), source, tr, val, seed)
        xg = XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.85,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=3,
            random_state=seed,
        )
        xg.fit(features(g)[1][tr], source[tr])
        for step in range(end + 1, last + 1):
            g, truth, ts = batch(end, step)
            t = ts == step
            n = t.sum()
            assert np.array_equal(truth[~t], source) and (ts[~t] <= end).all()
            cal = (~t) & (ts > end - 6) & (truth >= 0)
            masked = np.full(len(ts), -1)
            masked[cal] = truth[cal]
            masked[tr] = truth[tr]
            x = g.x.to(device)
            with torch.no_grad():
                v = torch.nn.functional.normalize(x, dim=1)
                idx = torch.cat(
                    [(u @ v.T).topk(11, dim=1).indices.cpu() for u in v.split(1024)]
                ).numpy()
                hg = IndexHypergraph(idx)
                xe = hypergraph_propagation(g.x, hg, 2, 0.5)
            q = inputs(g, adjacency(g, device), hg, xe, model, tr, cal, t, masked)
            st, pred, *_ = policy(q)
            xt = xg.predict(features(g)[1][t], output_margin=True)
            for arm, w, mode in [
                ("StructCP", st, "native"),
                ("StructCP", st, "quota"),
                ("StructCP_XG", xt, "native"),
                ("XG", xt, "quota"),
            ]:
                order = np.argsort(-w, kind="stable")
                al = pred == 1 if mode == "native" else np.zeros(n, bool)
                if mode == "quota":
                    al[order[: n // 25]] = True
                rv = np.zeros(n, bool)
                rv[order[~al[order]][: n // 20]] = True
                assert not (al & rv).any() and rv.sum() == n // 20
                z = truth[t]
                m = z == 0
                pos = z == 1
                u = z < 0
                fp = al[m].sum()
                a = al[u].sum()
                b = u.sum() - a
                h = (al | rv)[pos].sum()
                v = (al | rv)[u].sum()
                rows.append(
                    dict(
                        period=period,
                        arm=arm,
                        mode=mode,
                        step=step,
                        n=n,
                        epoch=ep,
                        unknown=u.sum(),
                        normal=m.sum(),
                        positive=pos.sum(),
                        alerts=al.sum(),
                        reviewed=rv.sum(),
                        unknown_review=rv[u].sum(),
                        unknown_alert=a,
                        known_fp=fp,
                        known_tp=al[pos].sum(),
                        known_capture=h,
                        cap=h / pos.sum(),
                        tpr=al[pos].mean(),
                        fpr=fp / m.sum(),
                        alarms=al.mean(),
                        missing=u.mean(),
                        unresolved=rv[u].sum() / rv.sum(),
                        fpr_min=fp / (m.sum() + b),
                        fpr_max=(fp + a) / (m.sum() + a),
                        cap_min=h / (pos.sum() + u.sum() - v),
                        cap_max=(h + v) / (pos.sum() + v),
                        defer=(pred == 2).mean() if mode == "native" else np.nan,
                    )
                )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("datasets/EllipticBitcoin/raw"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--known-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(3)
    run(args.root, args.device, args.known_only).to_csv(sys.stdout, index=False)
