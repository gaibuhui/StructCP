"""StructCP revision. Inputs y contain training and calibration labels only."""

import numpy as np
from scipy.stats import rankdata


def features(ix, tr, y, walk):
    b = np.zeros(len(y))
    b[tr] = 1
    a = np.zeros_like(b)
    a[tr] = y[tr]
    prior = a.mean() / b.mean()

    def avg(x):
        return x[ix].mean(1)

    a1, b1 = avg(a), avg(b)
    k = ix.shape[1]
    return dict(
        walk=walk,
        kn=(k * a1 + prior) / (k * b1 + 1),
        kn2=(k * avg(a1) + prior) / (k * avg(b1) + 1),
        cov=avg(b1) / b.mean(),
    )


def score(q, mode="full", support=0.4, count=20, scale=0.8, residual=0.25):
    s, r = q["hg"], q["raw"]
    if mode == "raw":
        return r
    if mode == "hg":
        return s
    z = ((r if mode == "replace" else s) + r + 2 * q["walk"] + q["kn"] + q["kn2"]) / 6
    if mode == "unlabeled":
        z = (s + r) / 2
    if mode == "nowalk":
        z = (s + r + q["kn"] + q["kn2"]) / 4
    sparse = q["t"] & (q["cov"] < support)
    if (
        mode != "nosupport"
        and sparse.sum() >= count
        and np.median(s[sparse]) > np.median(s[q["c"]])
    ):
        z = z * (residual + (1 - residual) * np.minimum(1, q["cov"] / scale))
    return z.astype("f")


def decide(x, lo, proposal):
    hi = max(lo, proposal)
    return np.where(x > hi, 1, np.where(x < lo, 0, 2)), hi


def policy(
    q,
    mode="full",
    seed=0,
    inject=(),
    level0=0.96,
    anchor=0.965,
    floor=0.925,
    strength=0.25,
    **options,
):
    s = score(q, mode, **options)
    t, c, y = q["t"], q["c"], q["y"]
    if not (y[t] == -1).all() or np.any(c & t):
        raise ValueError("Target labels must be masked and disjoint from calibration")
    neg = np.flatnonzero(c & (y == 0))
    pos = np.sort(s[c & (y == 1)])
    if len(neg) < 2:
        raise ValueError("Need two or more source calibration normals")
    lo = float(pos[len(pos) // 20]) if len(pos) else -np.inf
    r = 0.05 + 0.95 * rankdata(q["pr_hg"][0]) / len(s)
    co = q["cons_hg"].astype(float)
    base = co[neg]
    ref = s[neg].astype(float)
    ids = np.flatnonzero(
        t & (co >= np.median(base)) & (s <= ref.max() + max(1e-6, ref.std(ddof=1)))
    )
    if len(ids) and mode not in ("noppr", "plain"):
        ids = ids[r[ids] >= np.quantile(r[ids], 0.4)]
    if len(inject):
        assert t[inject].all()
        ids = np.union1d(ids, inject)
    ids = ids[np.argsort(-co[ids], kind="stable")[: len(neg)]]
    if mode in ("fixed", "raw", "hg"):
        ids = ids[:0]
    ix = np.r_[neg, ids]
    v = s[ix].astype(float)
    m = np.partition(base, (len(base) - 1) // 2)[(len(base) - 1) // 2]
    w = np.exp(
        np.clip((co[ix] - m) / (base.std(ddof=1) + 1e-8), np.log(0.05), np.log(20.0))
    )
    if mode not in ("noppr", "gate"):
        w *= r[ix]
    if mode in ("uniform", "plain", "raw", "hg", "fixed"):
        w[:] = 1.0
    if mode == "random":
        w = np.random.default_rng(seed).permutation(w)
    w[len(neg) :] *= {"disc25": 0.25, "disc100": 1}.get(mode, 0.5)
    order = np.argsort(v, kind="stable")
    cw = np.cumsum(w[order])
    level = min(1, level0 * (1 + 1 / len(ix)))
    pool = v[order[np.searchsorted(cw, level * cw[-1])]]
    adjusted = anchor + strength * (max(floor, (ref <= pool).mean()) - anchor)
    proposal = float(np.quantile(ref, adjusted))
    if mode == "fixed":
        proposal = float(np.quantile(ref, 0.965))
    if mode in ("raw", "hg"):
        proposal = float(
            np.sort(ref)[min(len(ref), int(np.ceil(0.95 * (len(ref) + 1)))) - 1]
        )
    if mode == "unguarded":
        proposal = float(pool)
    st = s[t].astype(float)
    pred, hi = decide(st, lo, proposal)
    return st, pred, lo, hi, proposal, v, w, ids
