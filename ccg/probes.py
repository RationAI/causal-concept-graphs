"""Linear probes: is a known concept linearly readable from a latent space?

This is representation with a restricted probe class in the sense of the notes
(affine maps followed by a fixed link): a concept ``c`` is represented at layer ``l``
if some affine ``π`` gives ``π ∘ h_l ≈ c``. All targets are probed at once by one
linear layer on standardised features; every target has its own output units, so the
probes are independent. Scores on held-out examples: accuracy for binary and
categorical targets (over the examples the concept applies to), R² for regression.
"""

import torch
import torch.nn.functional as F
from torch import nn

from ccg.data.targets import MISSING, Target


def _standardise(
    train: torch.Tensor, test: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    mean, std = train.mean(0), train.std(0) + 1e-6
    return (train - mean) / std, (test - mean) / std


def fit_probes(
    train_x: torch.Tensor,
    train_targets: dict[str, Target],
    test_x: torch.Tensor,
    test_targets: dict[str, Target],
    epochs: int = 200,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
) -> dict[str, float]:
    """Fit a linear probe per target on ``train_x`` and score it on ``test_x``."""
    device = train_x.device
    x, x_test = _standardise(train_x.float(), test_x.float())
    names = list(train_targets)
    sizes = [max(train_targets[n].classes, test_targets[n].classes) for n in names]
    offsets = [sum(sizes[:k]) for k in range(len(sizes))]
    scale = {
        n: (t.values.float().mean(), t.values.float().std() + 1e-6)
        for n, t in train_targets.items()
        if t.kind == "regression"
    }
    probe = nn.Linear(x.shape[1], sum(sizes)).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=weight_decay)

    def outputs(out: torch.Tensor, k: int) -> torch.Tensor:
        return out[:, offsets[k] : offsets[k] + sizes[k]]

    def loss_of(out: torch.Tensor, k: int) -> torch.Tensor:
        target = train_targets[names[k]]
        values = target.values.to(device)
        if target.kind == "binary":
            return F.binary_cross_entropy_with_logits(outputs(out, k)[:, 0], values)
        if target.kind == "categorical":
            if (values == MISSING).all():
                return out.new_zeros(())
            return F.cross_entropy(outputs(out, k), values, ignore_index=MISSING)
        mean, std = scale[names[k]]
        return F.mse_loss(outputs(out, k)[:, 0], (values - mean) / std)

    for _ in range(epochs):
        optimizer.zero_grad()
        out = probe(x)
        loss = sum((loss_of(out, k) for k in range(len(names))), x.new_zeros(()))
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        out = probe(x_test)
        scores = {}
        for k, name in enumerate(names):
            target = test_targets[name]
            values = target.values.to(device)
            predicted = outputs(out, k)
            if target.kind == "binary":
                scores[name] = float(
                    ((predicted[:, 0] > 0) == values.bool()).float().mean()
                )
            elif target.kind == "categorical":
                valid = values != MISSING
                correct = predicted.argmax(1)[valid] == values[valid]
                scores[name] = (
                    float(correct.float().mean()) if valid.any() else float("nan")
                )
            else:
                mean, std = scale[name]
                residual = values - (predicted[:, 0] * std + mean)
                total = ((values - values.mean()) ** 2).sum()
                scores[name] = float(1 - (residual**2).sum() / total)
    return scores


def baseline_scores(
    train_targets: dict[str, Target], test_targets: dict[str, Target]
) -> dict[str, float]:
    """Scores of predicting the most frequent training label (R² of the mean: ≤ 0)."""
    scores = {}
    for name, target in train_targets.items():
        test = test_targets[name].values
        if target.kind == "regression":
            residual = test.float() - target.values.float().mean()
            total = ((test.float() - test.float().mean()) ** 2).sum()
            scores[name] = float(1 - (residual**2).sum() / total)
            continue
        values = target.values[target.values != MISSING].long()
        majority = int(torch.bincount(values).argmax()) if len(values) else 0
        valid = test != MISSING
        scores[name] = float((test[valid].long() == majority).float().mean())
    return scores
