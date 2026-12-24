from __future__ import annotations
from typing import Any

"Separate-graph controls for the matched calibration comparison."
import numpy as np
import torch
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors


def _to_numpy(v):
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().numpy()
    return np.asarray(v)


def pca_project(x, pca_dim: int = 16):
    X = _to_numpy(x).astype(np.float64)
    n, d = X.shape
    pca_dim = max(1, min(int(pca_dim), d, n))
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    z = U[:, :pca_dim] * S[:pca_dim]
    eig = S[:pca_dim] ** 2 / max(n - 1, 1)
    return (z, np.clip(eig, 1e-12, None))


def _unique_undirected_pairs(src, dst, n_nodes):
    mn = np.minimum(src, dst)
    mx = np.maximum(src, dst)
    key = mn.astype(np.int64) * (n_nodes + 1) + mx.astype(np.int64)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    uniq = np.ones(len(ks), dtype=bool)
    uniq[1:] = ks[1:] != ks[:-1]
    return (mn[order][uniq], mx[order][uniq])


def anisotropic_density_knn(
    x,
    pca_dim: int = 16,
    k: int = 15,
    h: float = 1.0,
    max_edges=None,
    *,
    n_jobs: int = -1,
):
    z, eig = pca_project(x, pca_dim)
    scale = np.sqrt(eig)
    scale = np.clip(scale, 1e-06, None)
    zs = z / (h * scale)
    n = zs.shape[0]
    n_nbr = min(int(k) + 1, n)
    nn = NearestNeighbors(n_neighbors=n_nbr, metric="euclidean", n_jobs=n_jobs)
    nn.fit(zs)
    dist, idx = nn.kneighbors(zs)
    dist, idx = (dist[:, 1:], idx[:, 1:])
    if idx.shape[1] == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    sim = np.exp(-0.5 * dist**2)
    src = np.repeat(np.arange(n), idx.shape[1])
    dst = idx.ravel()
    m = src != dst
    src, dst, s = (src[m], dst[m], sim.ravel()[m])
    _src, _dst, _s = (src, dst, s)
    src = np.concatenate([_src, _dst])
    dst = np.concatenate([_dst, _src])
    s = np.concatenate([_s, _s])
    usrc, udst = _unique_undirected_pairs(src, dst, n)
    np.minimum(usrc, udst).astype(np.int64) * (n + 1) + np.maximum(usrc, udst).astype(
        np.int64
    )
    lookup = {}
    for a, b, sv in zip(src.tolist(), dst.tolist(), s.tolist()):
        kk = (min(a, b), max(a, b))
        if kk not in lookup or sv > lookup[kk]:
            lookup[kk] = sv
    s_out = np.array(
        [lookup[int(a), int(b)] for a, b in zip(usrc.tolist(), udst.tolist())],
        dtype=np.float64,
    )
    if max_edges is not None and len(usrc) > max_edges:
        keep = np.argsort(-s_out)[:max_edges]
        usrc, udst, s_out = (usrc[keep], udst[keep], s_out[keep])
    return (usrc, udst, s_out)


def densify_graph(
    x,
    edge_index,
    pca_dim: int = 16,
    density_k: int = 15,
    h: float = 1.0,
    max_edges=None,
    *,
    n_jobs: int = -1,
):
    ei = _to_numpy(edge_index)
    if ei.shape[0] != 2:
        ei = ei.T
    n = x.shape[0] if not isinstance(x, torch.Tensor) else x.shape[0]
    usrc, udst, _ = anisotropic_density_knn(
        x, pca_dim, density_k, h, max_edges, n_jobs=n_jobs
    )
    all_src = np.concatenate([ei[0].astype(np.int64), usrc])
    all_dst = np.concatenate([ei[1].astype(np.int64), udst])
    src_u, dst_u = _unique_undirected_pairs(all_src, all_dst, n)
    out = np.vstack([src_u, dst_u])
    return torch.from_numpy(out).long()


def ppr_from_seed(
    edge_index,
    n,
    seed,
    restart: float = 0.15,
    K: int = 60,
    tol: float = 1e-06,
    symmetrize: bool = True,
):
    ei = _to_numpy(edge_index)
    if ei.shape[0] != 2:
        ei = ei.T
    src, dst = (ei[0].astype(np.int64), ei[1].astype(np.int64))
    m = src != dst
    src, dst = (src[m], dst[m])
    data = np.ones(src.shape[0], dtype=np.float64)
    A = sp.coo_matrix((data, (src, dst)), shape=(n, n)).tocsr()
    if symmetrize:
        A = A.maximum(A.T)
    out_deg = np.asarray(A.sum(axis=1)).ravel()
    out_deg = np.clip(out_deg, 1, None)
    P = sp.diags(1.0 / out_deg) @ A
    PT = P.T.tocsr()
    seed = np.asarray(seed, dtype=np.float64).ravel()
    seed = seed / seed.sum()
    pi = seed.copy()
    alpha = float(restart)
    for _ in range(int(K)):
        pi_new = (1.0 - alpha) * (PT @ pi) + alpha * seed
        delta = float(np.abs(pi_new - pi).sum())
        pi = pi_new
        if delta < tol:
            break
    return pi


def rank01(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    order = np.argsort(np.argsort(v))
    return (order + 1) / max(len(v), 1)


def weighted_quantile(
    values: torch.Tensor, weights: torch.Tensor, q: float
) -> torch.Tensor:
    v = values.flatten()
    w = weights.flatten().clamp(min=1e-12)
    order = torch.argsort(v)
    v_s, w_s = (v[order], w[order])
    cw = torch.cumsum(w_s, dim=0)
    cw = cw / cw[-1]
    idx = int(torch.searchsorted(cw, torch.tensor(q, device=cw.device)).item())
    idx = min(idx, v_s.numel() - 1)
    return v_s[idx]


def _consistency_weight(
    c: torch.Tensor,
    c_test: torch.Tensor,
    eps: float = 1e-08,
    clip_range=(0.05, 20.0),
    clip_ratio=None,
    use_calib_stat: bool = False,
    c_cal_stat: torch.Tensor = None,
):
    if use_calib_stat and c_cal_stat is not None:
        stat_src = c_cal_stat.float()
    else:
        stat_src = c_test
    ref = stat_src.median()
    w = torch.exp((c - ref) / (stat_src.std() + eps))
    if clip_ratio is not None:
        r = float(clip_ratio)
        wbar = w.mean()
        w = w.clamp(min=r * wbar, max=wbar / r)
    elif clip_range is not None:
        lo, hi = clip_range
        w = w.clamp(min=lo, max=hi)
    return w / w.mean()


def structcp_ppr_threshold(
    s_cal: torch.Tensor,
    y_cal: torch.Tensor,
    c_cal: torch.Tensor,
    s_test: torch.Tensor,
    c_test: torch.Tensor,
    ppr_test: torch.Tensor | None = None,
    alpha: float = 0.05,
    alpha_max: float = 0.1,
    tau_quantile: float = 0.5,
    score_quantile: float = 0.75,
    ppr_quantile: float = 0.4,
    w_pseudo: float = 0.5,
    max_pseudo_ratio: float = 1.0,
    weight_mode: str = "struct",
    adaptive: bool = False,
    extra_pseudo_mask: torch.Tensor | None = None,
    pseudo_score_floor: float | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    normal = y_cal == 0
    s_cal_n = s_cal[normal].flatten()
    c_cal_n = c_cal[normal].flatten()
    s_test = s_test.flatten()
    c_test = c_test.flatten()
    tau = torch.quantile(c_cal_n, tau_quantile)
    gamma = 4.0 * (1.0 - score_quantile) if score_quantile is not None else 1.0
    s_upper = s_cal_n.max() + gamma * s_cal_n.std().clamp(min=1e-06)
    pseudo_mask = (c_test >= tau) & (s_test <= s_upper)
    s_floor = None
    if pseudo_score_floor is not None:
        s_floor = torch.quantile(s_cal_n, float(pseudo_score_floor))
        pseudo_mask = pseudo_mask & (s_test >= s_floor)
    tau_ppr = None
    if ppr_test is not None:
        cand = pseudo_mask
        if cand.any():
            tau_ppr = torch.quantile(ppr_test[cand], ppr_quantile)
            pseudo_mask = pseudo_mask & (ppr_test >= tau_ppr)
    if extra_pseudo_mask is not None:
        pseudo_mask = pseudo_mask | extra_pseudo_mask.flatten().bool()
    s_pseudo = s_test[pseudo_mask]
    c_pseudo = c_test[pseudo_mask]
    cap = int(len(s_cal_n) * max_pseudo_ratio)
    if s_pseudo.numel() > cap:
        keep = torch.topk(c_pseudo, cap).indices
        s_pseudo, c_pseudo = (s_pseudo[keep], c_pseudo[keep])
    s_all = torch.cat([s_cal_n, s_pseudo])
    c_all = torch.cat([c_cal_n, c_pseudo])
    if weight_mode == "uniform":
        w = torch.ones_like(c_all)
    elif weight_mode == "contrastive":
        w = c_all + 1e-08
    else:
        w = _consistency_weight(
            c_all,
            c_test,
            clip_range=(0.05, 20.0),
            use_calib_stat=True,
            c_cal_stat=c_cal_n,
        )
    if s_pseudo.numel() > 0:
        w[len(s_cal_n) :] *= float(w_pseudo)
    n = float(s_all.numel())
    ess = float(w.sum() ** 2 / (w**2).sum())
    if adaptive:
        decay = float(min(1.0, max(0.0, 1.0 - ess / max(n, 1.0))))
        alpha_eff = min(alpha_max, alpha + (alpha_max - alpha) * decay)
    else:
        decay, alpha_eff = (0.0, float(alpha))
    level = min(1.0, (1 - alpha_eff) * (n + 1) / n)
    thr = weighted_quantile(s_all, w, level)
    info = {
        "threshold": float(thr),
        "alpha_eff": float(alpha_eff),
        "decay": decay,
        "ess": ess,
        "n_pool": int(s_all.numel()),
        "n_pseudo": int(s_pseudo.numel()),
        "n_cal_normal": int(s_cal_n.numel()),
        "tau": float(tau),
        "tau_ppr": None if tau_ppr is None else float(tau_ppr),
        "w_pseudo": float(w_pseudo),
        "weight_mode": weight_mode,
        "s_upper": float(s_upper),
        "pseudo_score_floor": None
        if pseudo_score_floor is None
        else float(pseudo_score_floor),
        "s_floor": None if s_floor is None else float(s_floor),
    }
    return (thr, info)


def dual_thresholds(
    s_cal: torch.Tensor,
    y_cal: torch.Tensor,
    c_cal: torch.Tensor,
    s_test: torch.Tensor,
    c_test: torch.Tensor,
    ppr_test: torch.Tensor | None = None,
    alpha: float = 0.05,
    beta: float = 0.05,
    lambda_anomaly: torch.Tensor | None = None,
    clamp: bool = True,
    **thr_kw,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    if lambda_anomaly is None:
        la, info = structcp_ppr_threshold(
            s_cal, y_cal, c_cal, s_test, c_test, ppr_test, alpha=alpha, **thr_kw
        )
    else:
        la, info = (lambda_anomaly, {})
    s_anom = s_cal[y_cal == 1].flatten()
    if s_anom.numel() == 0:
        ln = torch.full_like(la, -float("inf"))
        info["n_cal_anomaly"] = 0
    else:
        n_anom = int(s_anom.numel())
        kk = min(n_anom, max(1, int(np.ceil(beta * (n_anom + 1)))))
        ln = torch.sort(s_anom).values[kk - 1].to(la)
        info["n_cal_anomaly"] = n_anom
    if clamp and float(ln) > float(la):
        la = ln
        info["clamped"] = True
    info.update(
        {
            "lambda_anomaly": float(la),
            "lambda_normal": float(ln),
            "band_width": float(la - ln),
        }
    )
    return (ln, la, info)


def decide(
    s: torch.Tensor, la: torch.Tensor, ln: torch.Tensor, degenerate: bool = False
) -> torch.Tensor:
    if degenerate and float(ln) >= float(la):
        ln = la
    return torch.where(
        (s >= la) & (s > ln),
        torch.tensor(1, device=s.device),
        torch.where(
            (s <= ln) & (s < la),
            torch.tensor(0, device=s.device),
            torch.tensor(2, device=s.device),
        ),
    )
