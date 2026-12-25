"""StructCP: frozen graph detector, empirical recalibration and budgeted review.

Install numpy scipy scikit-learn torch torch-geometric threadpoolctl.
Review experiments also require xgboost. Temporal replay requires pandas.
Tested with Python 3.9.25, torch 2.0.1+cu118, torch-geometric 2.6.1,
numpy 1.24.4, scipy 1.13.1, scikit-learn 1.6.1, threadpoolctl 3.6.0,
xgboost 2.1.4 and pandas 2.3.3. Use pytest for the tests.
Examples (run from this directory):
  python run_structcp.py --dataset demo --device cpu
  python run_structcp.py --dataset YelpChi --seed 610201 --runs 10 --deterministic
  python run_structcp.py --dataset Amazon --seed 610201 --runs 10 --controls
  python run_structcp.py --dataset YelpChi --seed 610401 --runs 10 --review
  python run_structcp.py --dataset Elliptic --seed 508301 --runs 3 --model GAT
  python run_structcp.py --dataset TFinance --seed 610301 --runs 5 --review --audits 50

Use --root to specify the datasets directory. Expected paths:
  GAD/Amazon.mat or GAD/YelpChi.mat with features, label and homo
  TFS/processed/TFinance.npz with feature, label and edge_index (2 x E)
  EllipticBitcoin/ in the PyG EllipticBitcoinDataset layout.
Target labels define the evaluation split and retrospective metrics only.
For pool-based policies, tail_gap and eq16_pass use test-normal labels.
eq18_status uses only scores and the supplied upper bound --q-max.
certificate_05 additionally requires pool_tail <= 0.05. Without a bound,
only failure for all admissible bounds is conclusive. A pass assumes a
valid bound for this batch. Never estimate the bound from evaluation labels.
Use --deterministic to require deterministic PyTorch kernels (may raise).
For replication set PYTHONHASHSEED=0 before launch and match the runtime
versions in each full row. Repeated GPU fits can vary even with this flag. Keep
each pool tail paired with the alarm count from the very same output row.
All fits start from scratch. Output is written to stdout, no checkpoints required.
"""

from pathlib import Path
import argparse, json, os, platform, random
from importlib.metadata import version
from types import SimpleNamespace
import numpy as np
import scipy.sparse as sp
from scipy.io import loadmat
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch
import graph as g
import structcp_policy as cp
import review
from hypergraph import KNNHypergraph, hypergraph_propagation, hyperedge_consistency


def load(root, name):
    if name == "demo":
        rng = np.random.default_rng(23)
        x = rng.normal(size=(600, 12)).astype("f")
        y = (rng.random(len(x)) < 0.2).astype(int)
        x[:, 0] += y * 2
        e = rng.integers(0, len(x), (2, 2500))
        e = np.hstack([e, e[::-1]])
    elif name == "TFinance":
        with np.load(root / "TFS/processed/TFinance.npz", allow_pickle=False) as data:
            x = data["feature"].astype("f")
            y = data["label"].ravel()
            e = data["edge_index"]
    elif name == "Elliptic":
        from torch_geometric.datasets import EllipticBitcoinDataset

        d = EllipticBitcoinDataset(root=str(root / "EllipticBitcoin"))[0]
        y = d.y.numpy().ravel()
        known = y != 2
        x = d.x.numpy()[known]
        y = y[known]
        idx = np.full(len(known), -1)
        idx[known] = np.arange(len(y))
        e = idx[d.edge_index.numpy()]
        e = e[:, (e >= 0).all(0)]
    else:
        data = loadmat(root / "GAD" / f"{name}.mat")
        x = data["features"]
        x = x.toarray() if sp.issparse(x) else x
        y = data["label"].ravel()
        a = data["homo"]
        a = sp.coo_matrix(a + a.T)
        e = np.stack([a.row, a.col])
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Binary evaluation labels required")
    x = StandardScaler().fit_transform(x.astype("f")).astype("f")
    return SimpleNamespace(
        x=torch.from_numpy(x), edge_index=torch.tensor(e, dtype=torch.long)
    ), y.astype(int)


def prepare(data, device, kind):
    edge = (
        g.adjacency(data, device)
        if kind == "BWGNN"
        else g.sample(data.edge_index, len(data.x), device)
    )
    hg = KNNHypergraph(data.x, n_jobs=2)
    xe = hypergraph_propagation(data.x, hg, 2, 0.5)
    return edge, hg, xe


def inputs(data, edge, hg, xe, model, tr, cal, test, masked):
    if (
        test[tr].any()
        or cal[tr].any()
        or (cal & test).any()
        or (masked[test] != -1).any()
    ):
        raise ValueError("Invalid partitions or exposed target labels")
    device = next(model.parameters()).device
    with torch.no_grad():
        raw, s = [
            model(x.to(device), edge).softmax(1)[:, 1].cpu() for x in (data.x, xe)
        ]
        co = hyperedge_consistency(s, hg, features=xe, cal_mask=torch.from_numpy(cal))
    ix = hg.knn_idx.numpy()
    walk = g.affinity(g.transition(data.edge_index, len(ix)), tr, masked[tr])[1]
    pr = g.walks(dict(g.graphs(ix))["hg"], cal & (masked == 0), test)
    return dict(
        tr=tr,
        c=cal,
        t=test,
        y=masked,
        raw=raw.numpy(),
        hg=s.numpy(),
        cons_hg=co.numpy(),
        pr_hg=pr,
        **cp.features(ix, tr, masked, walk),
    )


def queue(pred, w, budget):
    order = np.lexsort((np.arange(len(w)), -w, pred != 2))
    return order[pred[order] != 1][:budget]


def evaluate(z, s, pred, priority=None, budget=5):
    n = len(z)
    alarm = pred == 1
    defer = pred == 2
    ids = queue(pred, s if priority is None else priority, n * budget // 100)
    hits = int(z[ids].sum())
    return dict(
        fpr=alarm[~z].mean(),
        tpr=alarm[z].mean(),
        fnr=(pred[z] == 0).mean(),
        alarms=alarm.mean(),
        defer=defer.mean(),
        reviewed=len(ids),
        review_hits=hits,
        backlog=(defer.sum() - defer[ids].sum()) / n,
        capture=(alarm[z].sum() + hits) / z.sum(),
        auc=roc_auc_score(z, s),
        ranked_capture=z[np.argsort(-s, kind="stable")[: n // 25 + n // 20]].sum()
        / z.sum(),
    )


def separate(data, xe, q):
    import controls as c

    a, t, y = q["c"], q["t"], q["y"]
    edges = c.densify_graph(xe, data.edge_index, n_jobs=2)
    ppr = c.rank01(c.ppr_from_seed(edges, len(y), a & (y == 0))).astype("f")
    co = q["cons_hg"]
    for name, s in [("Base", q["hg"]), ("Separate", cp.score(q))]:
        args = [torch.from_numpy(v) for v in [s[a], y[a], co[a], s[t], co[t], ppr[t]]]
        guard = None
        if name == "Separate":
            pool, _ = c.structcp_ppr_threshold(*args, alpha=0.04)
            ref = args[0][args[1] == 0]
            pct = float(np.mean(ref.numpy() <= float(pool)))
            guard = torch.quantile(ref, 0.965 + 0.25 * (max(0.925, pct) - 0.965))
        lo, hi, _ = c.dual_thresholds(*args, lambda_anomaly=guard)
        yield name, s[t], c.decide(args[3], hi, lo).numpy()


def audit(z, w, draws, seed):
    n = len(z)
    b = n // 50
    r = n // 20 - b
    order = np.argsort(-w, kind="stable")
    for j in range(draws):
        al, used, _, _ = review.stratified_policy(
            z, order, r, b, np.random.default_rng(100 * seed + j)
        )
        used[order[~(al | used)[order]][:r]] = True
        yield dict(
            draw=j,
            reviewed=int(used.sum()),
            post_fpr=al[~z].sum() / max(1, (~z & ~used).sum()),
            recall=al[z].mean(),
            capture=(al | used)[z].mean(),
            silent=bool(not al.any()),
        )


def runtime(device):
    return dict(
        python=platform.python_version(),
        platform=platform.system(),
        packages={
            k: version(k)
            for k in (
                "numpy",
                "scipy",
                "scikit-learn",
                "torch",
                "torch-geometric",
                "threadpoolctl",
            )
        },
        device=str(device),
        gpu=torch.cuda.get_device_name(device)
        if str(device).startswith("cuda")
        else None,
        cuda=torch.version.cuda,
        threads=torch.get_num_threads(),
        deterministic=torch.are_deterministic_algorithms_enabled(),
        hash_seed=os.environ.get("PYTHONHASHSEED"),
        cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    )


def diagnostics(z, s, hi, v, w, q_max):
    check = review.monitor(s, v, w, hi, q_max)
    gap = review.tail(v, w, hi, np.sort(s[~z]))[0]
    return dict(**check, tail_gap=gap, eq16_pass=gap <= 0)


def run(args):
    q_max = getattr(args, "q_max", None)
    if q_max is not None and not 0 <= q_max < 1:
        raise ValueError("q_max must lie in [0,1)")
    if getattr(args, "deterministic", False):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    data, y = load(args.root, args.dataset)
    edge, hg, xe = prepare(data, args.device, args.model)
    for seed in range(args.seed, args.seed + args.runs):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        tr, val, cal, test, _ = g.split(data.x.numpy(), y, seed)
        if any(len(np.unique(y[idx])) < 2 for idx in (tr, val, test)):
            raise ValueError("Training, validation and evaluation need both classes")
        model, epoch = g.train(
            data.x.to(args.device), edge, y, tr, val, seed, args.model
        )
        model.requires_grad_(False)
        masked = np.where(cal, y, -1)
        masked[tr] = y[tr]
        q = inputs(data, edge, hg, xe, model, tr, cal, test, masked)
        z = y[test] == 1
        meta = dict(seed=seed, model=args.model, dataset=args.dataset, epoch=epoch)
        modes = ["full"]
        if args.controls:
            modes += "raw hg fixed gate uniform plain noppr random nosupport nowalk unlabeled replace unguarded disc25 disc100".split()
        for mode in modes:
            s, pred, lo, hi, _, v, w, _ = cp.policy(q, mode, seed)
            yield dict(
                **meta,
                arm=mode,
                **evaluate(z, s, pred),
                min_deferred=review.prefix_min(s, z),
                **diagnostics(z, s, hi, v, w, q_max),
                **({"runtime": runtime(args.device)} if mode == "full" else {}),
            )
        if args.controls:
            for name, s, pred in separate(data, xe, q):
                yield dict(**meta, arm=name, **evaluate(z, s, pred))
        if args.tune:
            if args.model != "BWGNN":
                raise ValueError("Adaptation requires BWGNN")
            from adaptation import adapt

            torch.manual_seed(seed)
            adapted = adapt(model, data.x.to(args.device), edge, 70).cpu().numpy()
            for mode in ["full", "fixed"]:
                s, pred, _, hi, _, v, w, _ = cp.policy(dict(q, raw=adapted), mode)
                yield dict(
                    **meta,
                    arm="adapted_" + mode,
                    **evaluate(z, s, pred),
                    **diagnostics(z, s, hi, v, w, q_max),
                )
        if args.review or args.audits:
            s, pred, *_ = cp.policy(q)
            x = review.features(data)[1]
            orders = {
                "score": s,
                "two_fold": review.cfscore(x, q, masked, seed),
                "source_tree": review.fit(x, masked, tr, seed)[test],
            }
            for order, w in orders.items():
                if args.review:
                    for budget in range(1, 6):
                        yield dict(
                            **meta,
                            arm=order,
                            budget=budget,
                            **evaluate(z, s, pred, w, budget),
                        )
                for row in audit(z, w, args.audits, seed):
                    yield dict(**meta, arm="audit_" + order, **row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--root", type=Path, default=Path("datasets"))
    p.add_argument(
        "--dataset",
        choices=["demo", "Amazon", "YelpChi", "Elliptic", "TFinance"],
        default="demo",
    )
    p.add_argument("--model", choices=["BWGNN", "GCN", "GAT"], default="BWGNN")
    p.add_argument("--seed", type=int, default=610201)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--controls",
        action="store_true",
        help="Evaluate matched controls and ablations",
    )
    p.add_argument(
        "--tune",
        action="store_true",
        help="Use external TUNE aligner, see adaptation.py",
    )
    p.add_argument(
        "--review",
        action="store_true",
        help="Compare deferred-first rankings at 1-5 percent",
    )
    p.add_argument(
        "--audits",
        type=int,
        default=0,
        help="Number of same-batch randomized audit simulations per ranking",
    )
    p.add_argument(
        "--q-max",
        type=float,
        help="Operator-provided anomaly fraction upper bound in [0,1)",
    )
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="Require deterministic PyTorch kernels",
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        for record in run(args):
            print(json.dumps(record, allow_nan=False), flush=True)
