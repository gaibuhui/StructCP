"""Graph construction, source fits and class walks for StructCP."""

import torch
import numpy as np
import scipy.sparse as sp
from scipy import sparse
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv, GCNConv
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from bwgnn import BWGNN


class Fast(BWGNN):
    def forward(self, x, A):
        h = F.relu(self.lin_in2(F.relu(self.lin_in1(x))))
        u = A @ h
        v = A @ u
        parts = [0.375 * (h + 2 * u + v), 0.75 * (h - v), 0.375 * (h - 2 * u + v)]
        z = torch.cat([F.relu(m(b)) for m, b in zip(self.filters, parts)], dim=1)
        return self.lin_out2(F.relu(self.lin_out1(z)))


def adjacency(g, device):
    i, j = g.edge_index.numpy()
    n = len(g.x)
    a = sp.csr_matrix((np.ones(len(i), np.float32), (i, j)), shape=(n, n)) + sp.eye(
        n, dtype="f", format="csr"
    )
    d = sp.diags(np.asarray(a.sum(1)).ravel() ** (-0.5))
    a = (d @ a @ d).tocsr()
    a.sort_indices()
    return torch.sparse_csr_tensor(
        a.indptr, a.indices, a.data, size=a.shape, device=device
    )


def split(x, y, seed):
    normal = np.flatnonzero(y == 0)
    labels = KMeans(n_clusters=6, random_state=seed, n_init=10).fit_predict(x[normal])
    held = np.zeros(len(x), bool)
    held[normal] = np.isin(labels, np.argsort(np.bincount(labels, minlength=6))[:2])
    seen = np.random.RandomState(seed).permutation(np.flatnonzero(~held))
    a, b = int(0.4 * len(seen)), int(0.2 * len(seen))
    cal = np.zeros(len(x), bool)
    cal[seen[a : a + b]] = True
    test = held.copy()
    test[seen[a + b :]] = True
    val, tr = np.split(
        np.random.default_rng(seed).permutation(np.flatnonzero(~(cal | test))), [a // 5]
    )
    assert not (test & cal).any() and len(tr) + len(
        val
    ) + cal.sum() + test.sum() == len(x)
    return tr, val, cal, test, held


def train(x, A, y, tr, val, seed, kind="BWGNN"):
    torch.manual_seed(seed)
    device = x.device
    model = (
        Fast(x.shape[1], 128, 2, 2) if kind == "BWGNN" else Net(x.shape[1], kind)
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-5)
    yt = torch.tensor(y[tr], device=device, dtype=torch.long)
    weight = torch.tensor(
        [1.0, (len(yt) - int(yt.sum())) / int(yt.sum())], device=device
    )
    best = -1
    for k in range(1, 31):
        opt.zero_grad()
        F.cross_entropy(model(x, A)[tr], yt, weight=weight).backward()
        opt.step()
        if k in (1, 10, 20, 30):
            with torch.no_grad():
                auc = roc_auc_score(y[val], model(x, A).softmax(1)[val, 1].cpu())
                if auc > best:
                    best, ep, state = (
                        auc,
                        k,
                        {key: v.clone() for key, v in model.state_dict().items()},
                    )
    model.load_state_dict(state)
    return model.eval(), ep


def sample(edge, n, device):
    # uniform positions without replacement within each source row; self-loops added by PyG
    src, dst = edge.numpy()
    M = sparse.csr_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(n, n))
    M.setdiag(0)
    M.eliminate_zeros()
    rng = np.random.default_rng(508330)

    def row(i):
        a, b = M.indptr[i : i + 2]
        v = M.indices[a:b]
        return rng.choice(v, 32, replace=False) if len(v) > 32 else v

    rows = [row(i) for i in range(n)]
    return torch.tensor(
        np.stack([np.concatenate(rows), np.repeat(np.arange(n), list(map(len, rows)))]),
        dtype=torch.long,
        device=device,
    )


class Net(nn.Module):
    def __init__(self, d, kind):
        super().__init__()
        layer = GATConv if kind == "GAT" else GCNConv
        self.a = layer(d, 16)
        self.b = layer(16, 2)

    def forward(self, x, edge):
        return self.b(torch.relu(self.a(x, edge)), edge)


def transition(edges, n):
    src, dst = np.asarray(edges, dtype=np.int64)
    keep = src != dst
    adj = sp.csr_matrix((np.ones(keep.sum()), (src[keep], dst[keep])), shape=(n, n))
    adj = adj.maximum(adj.T)
    return (sp.diags(1 / np.maximum(np.asarray(adj.sum(1)).ravel(), 1)) @ adj).T.tocsr()


def walk(pt, ids):
    assert len(ids)
    seed = np.zeros(pt.shape[0])
    seed[ids] = 1 / len(ids)
    mass = seed.copy()
    for _ in range(60):
        new = 0.85 * (pt @ mass) + 0.15 * seed
        delta = np.abs(new - mass).sum()
        mass = new
        if delta < 1e-6:
            break
    assert np.isfinite(mass).all() and np.min(mass) >= 0
    return mass


def affinity(pt, tr, train_y):
    p0 = walk(pt, tr[train_y == 0])
    p1 = walk(pt, tr[train_y == 1])
    total = p0 + p1
    risk = np.divide(p1, total, out=np.full_like(total, 0.5), where=total > 0)
    prior = train_y.mean()
    prob = prior * risk / (prior * risk + (1 - prior) * (1 - risk))
    return risk, prob, p0, p1, total


def graphs(ix):
    n, w = ix.shape
    E = sparse.csr_matrix(
        (np.ones(n * w), ix.ravel(), np.arange(0, n * w + 1, w)), shape=(n, n)
    )
    a = E.maximum(E.T).tocsr()
    a.setdiag(1)
    a.sort_indices()
    yield "knn", a
    yield "hg", (E.T @ E / w).tocsr()


def walks(a, normal, test):
    p = np.column_stack([normal, test]).astype(float)
    p /= p.sum(0)
    u = p.copy()
    deg = np.asarray(a.sum(1))
    # Marginal zero degree is handled by an implicit absorbing self-loop.
    for _ in range(60):
        u = 0.15 * p + 0.85 * (a @ (u / np.maximum(deg, 1e-15)) + u * (deg == 0))
    assert np.allclose(u.sum(0), 1)
    return u.T
