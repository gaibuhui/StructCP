"""Optional TUNE comparison on a frozen BWGNN.

Place the original TUNE models_GADBench package on PYTHONPATH to use this
diagnostic. The tested models_GADBench/aligner.py has SHA-256
4d4153c8b5ddf725d62ff19edc25ab5716c3eb86d06691d9dcbd22dbb3d2f816.
Its forward path uses X + Linear(X). The two 64-wide edge layers are inactive.
No third-party sources or model files are bundled.
"""

import torch
from torch.nn import functional as F
from models_GADBench.aligner import Aligner


def graph_and_dual(model, x, edges):
    features = {}

    def save_projection(_module, _inputs, output):
        features["projected"] = F.relu(output)

    def save_graph(_module, inputs):
        features["graph"] = inputs[0]

    handle1 = model.lin_in2.register_forward_hook(save_projection)
    handle2 = model.lin_out1.register_forward_pre_hook(save_graph)
    try:
        logits = model(x, edges)
    finally:
        handle1.remove()
        handle2.remove()
    return (
        logits,
        features["graph"],
        features["projected"].repeat(1, len(model.filters)),
    )


def head(model, features):
    return model.lin_out2(F.relu(model.lin_out1(features)))


def divergence(p, q):
    p, q = p.sigmoid(), q.sigmoid()
    p, q = p / p.sum(-1, keepdim=True), q / q.sum(-1, keepdim=True)
    return (p * (p.clamp_min(1e-12).log() - q.clamp_min(1e-12).log())).sum(-1).mean()


def adapt(model, x, edges, epochs):
    aligner = Aligner(x.size(1), [64, 64, 1]).to(x.device)
    width = model.lin_out1.in_features
    estimator = torch.nn.Linear(width, width).to(x.device)
    align_opt = torch.optim.Adam(aligner.parameters(), lr=1e-3)
    est_opt = torch.optim.Adam(estimator.parameters(), lr=1e-3)
    for _ in range(epochs):
        align_opt.zero_grad(set_to_none=True)
        est_opt.zero_grad(set_to_none=True)
        graph_logits, graph_hidden, dual_hidden = graph_and_dual(
            model, aligner(None, x), edges
        )
        dual_logits = head(model, dual_hidden)
        dual_n = max(1, int(0.7 * x.size(0)))
        dual_low = dual_logits[:, 1].detach().topk(dual_n, largest=False).indices
        joint = (
            graph_logits[dual_low, 1]
            .detach()
            .topk(max(1, int(0.7 * dual_n)), largest=False)
            .indices
        )
        selected = dual_low[joint]
        divergence(
            estimator(dual_hidden[selected].detach()), graph_hidden[selected].detach()
        ).backward()
        est_opt.step()
        divergence(graph_hidden, estimator(dual_hidden).detach()).backward()
        align_opt.step()
    with torch.no_grad():
        graph_logits, _, dual = graph_and_dual(model, aligner(None, x), edges)
        return (
            graph_logits.softmax(1)[:, 1]
            + head(model, estimator(dual)).softmax(1)[:, 1]
        ) / 2
