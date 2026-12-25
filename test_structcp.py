"""Run with python -m pytest -q. All fixtures are generated in memory."""

from types import SimpleNamespace
import numpy as np
import pytest
import torch
import structcp_policy as cp
from run_structcp import run, queue
from review import verify_bounds, monitor, stratified_policy


def test_strict_cutoffs_and_crossing():
    y, h = cp.decide(np.array([0.0, 0.5, 0.8, 1.0]), 0.5, 0.8)
    assert h == 0.8 and y.tolist() == [0, 2, 2, 1]
    y, h = cp.decide(np.array([0.0, 0.5, 1.0]), 0.5, 0.2)
    assert h == 0.5 and y.tolist() == [0, 2, 1]


def test_order():
    pred = np.array([0, 1, 2, 2, 0])
    scores = np.array([0.99, 1, 0.1, 0.1, 0.2])
    assert queue(pred, scores, 3).tolist() == [2, 3, 0]


def test_audit_inversion():
    assert verify_bounds() > 0


@pytest.mark.parametrize("model", ["BWGNN", "GCN", "GAT"])
def test_demo(model):
    torch.set_num_threads(2)
    opts = SimpleNamespace(
        dataset="demo",
        root=None,
        model=model,
        device="cpu",
        seed=610201,
        runs=1,
        controls=True,
        review=False,
        audits=0,
        tune=False,
    )
    rows = list(run(opts))
    assert {"full", "Base", "Separate", "fixed", "gate"} <= {row["arm"] for row in rows}
    for row in rows:
        for key in ["fpr", "tpr", "fnr", "capture", "defer", "backlog"]:
            assert 0 <= row[key] <= 1
        assert row["capture"] >= row["tpr"]


def test_monitor_strict_ties_and_valid_bound():
    scores = np.r_[np.zeros(24), 1.0]
    args = (scores, [0.0, 1.0], [19.0, 1.0], 0.0)
    assert monitor(*args)["certificate_05"] == "bound_required"
    r = monitor(*args, q_max=0.2)
    assert r["alarm_count"] == 1 and r["pool_tail"] == 0.05
    assert r["eq18_status"] == r["certificate_05"] == "passed"
    assert monitor(*args, q_max=0.201)["eq18_status"] == "failed"
    for x in [-0.1, 1, float("nan")]:
        with pytest.raises(ValueError):
            monitor(*args, q_max=x)


def test_monitor_later_jump_and_pool_limit():
    r = monitor(np.r_[np.zeros(24), 2.0], [0.0, 1.0], [19.0, 1.0], 0.0)
    assert not r["fails_at_h_for_all_bounds"] and r["eq18_status"] == "failed"
    r = monitor([0.0, 0.0], [0.0, 1.0], [9.0, 1.0], 0.0, 0.1)
    assert r["eq18_status"] == "passed" and r["certificate_05"] == "failed"
    r = monitor([0.0, 2.0], [0.0, 1.0], [19.0, 1.0], 0.0)
    assert r["fails_at_h_for_all_bounds"] and r["eq18_status"] == "failed"


def test_fifth_stratum_never_alarms():
    n = 20000
    labels = np.arange(n) < n * 16 // 100
    alarms, audited, charge, denom = stratified_policy(
        labels, np.arange(n), 600, 400, np.random.default_rng(12)
    )
    assert charge < denom // 20
    assert np.array_equal(alarms, labels & ~audited)
