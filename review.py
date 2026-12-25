"""Review priorities, retrospective feasibility and randomized audit simulation."""

from fractions import Fraction
from functools import lru_cache
import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata, hypergeom

CONFIDENCE_ERROR = 0.01


def features(g):
    x = g.x.numpy()
    i, j = g.edge_index.numpy()
    A = sp.csr_matrix((np.ones(len(i), np.float32), (i, j)), shape=(len(x),) * 2)
    A = A.maximum(A.T)
    A.setdiag(0)
    A.eliminate_zeros()
    deg = np.asarray(A.sum(1))
    m = (A @ x) / deg.clip(1)
    sd = np.sqrt(np.maximum((A @ (x * x)) / deg.clip(1) - m * m, 0))
    return x, np.column_stack([x, m, sd, x - m, np.log1p(deg)])


def fit(x, y, tr, seed):
    from xgboost import XGBClassifier

    model = XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.85,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=4,
        random_state=seed,
    )
    model.fit(x[tr], y[tr])
    return model.predict(x, output_margin=True)


def pu(x, positive, unlabeled, seed):
    idx = np.r_[positive, unlabeled]
    labels = np.zeros(len(idx), dtype="i")
    labels[: len(positive)] = 1
    from xgboost import XGBClassifier

    m = XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.85,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=4,
        random_state=seed,
    )
    m.fit(x[idx], labels)
    return m.predict(x, output_margin=True)


def cfscore(X, q, y, seed):
    t = q["t"]
    tr = q["tr"]
    pos = tr[y[tr] == 1]
    folds = np.array_split(
        np.random.default_rng(seed).permutation(np.flatnonzero(t)), 2
    )
    score = np.zeros(len(y))
    for j, f in enumerate(folds):
        raw = pu(X, pos, folds[1 - j], seed + j)
        score[f] = rankdata(raw[f]) / len(f)
    return score[t]


def prefix_min(s, y):
    # Score ties cannot be split. All normal decisions precede abstention, then alarms.
    order = np.argsort(s, kind="stable")
    v = y[order]
    ends = np.r_[0, np.flatnonzero(np.diff(s[order])) + 1, len(s)]
    pos = np.r_[0, v.cumsum()][ends]
    neg = ends - pos
    left = ends[pos <= pos[-1] // 20][-1]
    right = ends[neg[-1] - neg <= neg[-1] // 20][0]
    return int(max(0, right - left))


def monitor(scores, v, w, threshold, q_max=None):
    """Eq. 18 on the whole right tail, then the separate 5% pool condition.
    No labels. With no operator bound, q=0 is only a best-case rejection test.
    """
    if q_max is not None and not 0 <= q_max < 1:
        raise ValueError("q_max must lie in [0,1)")
    scores, v, w = map(np.asarray, (scores, v, w))
    if (
        not len(scores)
        or not len(v)
        or v.shape != w.shape
        or not np.isfinite(threshold)
        or not np.isfinite(scores).all()
        or not np.isfinite(v).all()
        or not np.isfinite(w).all()
        or (w <= 0).any()
    ):
        raise ValueError("Finite scores and positive pool weights required")
    # Compare strict tails using exact integer ratios of the stored weights.
    # Between pool jumps the target tail can only decrease.
    order = np.argsort(v)
    ratios = [float(x).as_integer_ratio() for x in w[order]]
    scale = max(d for _, d in ratios)
    sums = [0]
    for num, den in ratios:
        sums.append(sums[-1] + num * (scale // den))
    grid = np.unique(np.r_[threshold, v[v >= threshold]])
    ix = np.searchsorted(v[order], grid, side="right")
    alarms = len(scores) - np.searchsorted(np.sort(scores), grid, side="right")
    q = Fraction(str(q_max)) if q_max is not None else Fraction(0)
    total = sums[-1]
    mass = total - sums[ix[0]]
    gap = max(
        int(k) * total * q.denominator
        - len(scores) * (total - sums[j]) * (q.denominator - q.numerator)
        for k, j in zip(alarms, ix)
    )
    pool_ok = 20 * mass <= total

    def status(ok):
        if not ok:
            return "failed"
        return "bound_required" if q_max is None else "passed"

    return dict(
        threshold_h=float(threshold),
        pool_tail=mass / total,
        pool_tail_le_05=pool_ok,
        target_count=len(scores),
        alarm_count=int(alarms[0]),
        q_max=q_max,
        fails_at_h_for_all_bounds=bool(int(alarms[0]) * total > len(scores) * mass),
        eq18_status=status(gap <= 0),
        certificate_05=status(gap <= 0 and pool_ok),
    )


def tail(v, w, threshold, neg):
    # For strict > alarms evaluate weighted CDF minus test-negative CDF at the threshold
    # and every distinct subsequent pool value; only test jumps decrease this difference.
    ids = np.argsort(v)
    v = v[ids]
    w = w[ids].astype(np.longdouble)
    cw = np.r_[np.longdouble(0), np.cumsum(w)]
    g = np.unique(np.r_[threshold, v[v >= threshold]])
    a = v.searchsorted(g, "right")
    b = neg.searchsorted(g, "right")
    dif = cw[a] / cw[-1] - b.astype(np.longdouble) / len(neg)
    dif[(a == len(v)) & (b == len(neg))] = 0
    near = np.flatnonzero((np.abs(dif) < 1e-11) & (a < len(v)) & (b < len(neg)))
    if len(near):
        # exact comparison of the stored floating weights at ambiguous internal jumps
        num = [float(x).as_integer_ratio() for x in w]
        den = max(q for p, q in num)
        c = [0]
        for p, q in num:
            c.append(c[-1] + p * (den // q))
        for j in near:
            dif[j] = float(Fraction(c[a[j]], c[-1]) - Fraction(int(b[j]), len(neg)))
    return float(dif.max()), float(dif[0])


@lru_cache(maxsize=16384)
def remaining_bound(n, sampled, normals, upper):
    """Invert an exact one-sided test for a stratum's remaining normal count."""
    low, high = normals, normals + n - sampled
    while low < high:
        mid = (low + high + int(upper)) // 2
        if upper:
            if hypergeom.cdf(normals, n, mid, sampled) > CONFIDENCE_ERROR:
                low = mid
            else:
                high = mid - 1
        elif hypergeom.sf(normals - 1, n, mid, sampled) > CONFIDENCE_ERROR:
            high = mid
        else:
            low = mid + 1
    return low - normals


def verify_bounds():
    cases = 0
    for n in range(2, 14):
        for sampled in range(n + 1):
            low = np.array(
                [remaining_bound(n, sampled, m, False) for m in range(sampled + 1)]
            )
            high = np.array(
                [remaining_bound(n, sampled, m, True) for m in range(sampled + 1)]
            )
            for normals in range(n + 1):
                counts = np.arange(sampled + 1)
                probabilities = hypergeom.pmf(counts, n, normals, sampled)
                assert (
                    probabilities[normals - counts < low].sum()
                    <= CONFIDENCE_ERROR + 1e-12
                )
                assert (
                    probabilities[normals - counts > high].sum()
                    <= CONFIDENCE_ERROR + 1e-12
                )
                cases += 1
    return cases


def stratified_policy(y, ranking, priority, budget, rng):
    """Only strata 1-4 can alarm. Stratum 5 supplies the denominator bound only."""
    n = len(y)
    strata = np.split(ranking, [n * pct // 100 for pct in (4, 8, 12, 16)])
    if any(
        len(group) < len(draw)
        for group, draw in zip(strata, np.array_split(np.arange(budget), 5))
    ):
        raise ValueError("Audit allocation exceeds stratum size")
    remaining = []
    upper = []
    audited = np.zeros(n, dtype=bool)
    for i, ids in enumerate(strata):
        draws = budget // 5 + int(i < budget % 5)
        draw = rng.choice(ids, draws, replace=False)
        audited[draw] = True
        m = int((~y[draw]).sum())
        remaining.append(ids[~audited[ids]])
        if i < 4:
            upper.append(remaining_bound(len(ids), draws, m, True))
        else:
            lower = remaining_bound(len(ids), draws, m, False)

    # Reserve for the largest possible number of normals removed by priority review.
    limit = max(0, lower - priority) // 20
    risk_bound = 0
    alarm = np.zeros(n, dtype=bool)
    for ids, bound in zip(remaining, upper):
        if risk_bound + bound <= limit:
            alarm[ids] = True
            risk_bound += bound
        else:
            add = min(len(ids), limit - risk_bound)
            alarm[ids[:add]] = True
            risk_bound += add
            break
    assert audited.sum() == budget and risk_bound <= limit
    return alarm, audited, risk_bound, max(0, lower - priority)
