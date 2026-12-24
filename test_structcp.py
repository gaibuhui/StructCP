"""Run with python -m pytest -q. All fixtures are generated in memory."""

from types import SimpleNamespace
import numpy as np
import pytest
import torch
import structcp_policy as cp
from run_structcp import run, queue
from review import verify_bounds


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
