"""How good is a fitted concept autoencoder ``A = (E, D)`` at layer ``l``?

Evaluated on held-out images, with the same measures for every method:

- **Reconstruction**: ``R²`` of ``D(E(z))`` over all positions (1 - ‖ε‖² / total
  variance).
- **Fidelity**: the model with ``z_l`` replaced by ``D(E(z_l))`` at every position, i.e.
  ``f_A`` plus nothing (the residual dropped): its accuracy and its agreement with the
  model's own prediction.
- **Known concepts**: every concept's image score (mean activation over positions) is
  compared with every binary label by the AUC. For a signed method a concept may encode
  a label by its negative, so the AUC is taken as ``max(AUC, 1 - AUC)`` with the matching
  sign. Per label the best concept; per concept the best label.
- **Localisation**: for each label tied to a part, the best concept's map (its positive
  part, upsampled) on the images where the label holds and the part is visible: the
  fraction of its mass inside the part mask, against the mask's share of the image.
- **Dead concepts**: never active on the held-out positions (zero activation).
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ccg.activations.spatial import from_positions, grid, to_positions
from ccg.concepts.methods.base import ConceptAutoencoder
from ccg.data.targets import MISSING, Target
from ccg.models.layered import LayeredModel


@dataclass(frozen=True)
class Labels:
    """Binary labels ``(n, L)``, where they apply, and the target each comes from."""

    names: list[str]
    targets: list[str]
    values: torch.Tensor
    valid: torch.Tensor

    @property
    def levels(self) -> list[str]:
        return [t.partition("/")[0] for t in self.targets]


def binary_labels(
    targets: dict[str, Target], value_names: dict[str, list[str]] | None = None
) -> Labels:
    """One binary label per binary target and per value of each categorical target.

    A categorical value is named ``<target>=<value name>`` (the index without names);
    labels are not defined where the target is ``MISSING``. Regression targets are
    skipped.
    """
    value_names = value_names or {}
    names, sources, values, valid = [], [], [], []
    for name, target in targets.items():
        if target.kind == "binary":
            names.append(name)
            sources.append(name)
            values.append(target.values.bool())
            valid.append(torch.ones_like(target.values, dtype=torch.bool))
        elif target.kind == "categorical":
            present = target.values != MISSING
            labels = value_names.get(name) or [str(c) for c in range(target.classes)]
            for c, label in enumerate(labels):
                names.append(f"{name}={label}")
                sources.append(name)
                values.append(target.values == c)
                valid.append(present)
    return Labels(names, sources, torch.stack(values, 1), torch.stack(valid, 1))


def average_ranks(x: torch.Tensor) -> torch.Tensor:
    """Ranks (from 1) of every column of ``x``, ties sharing their mean rank."""
    columns = x.T.contiguous()
    ordered = columns.sort(1).values
    lower = torch.searchsorted(ordered, columns, right=False)
    upper = torch.searchsorted(ordered, columns, right=True)
    return ((lower + upper + 1).double() / 2).T


def auc(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """AUC of every score column ``(n, k)`` for every label column ``(n, L)``: ``(k, L)``.

    NaN where a label has only positives or only negatives.
    """
    ranks = average_ranks(scores.double())
    positives = labels.double().sum(0)
    negatives = len(labels) - positives
    rank_sums = ranks.T @ labels.double()
    result = (rank_sums - positives * (positives + 1) / 2) / (positives * negatives)
    return result.where((positives > 0) & (negatives > 0), torch.nan)


def label_auc(scores: torch.Tensor, labels: Labels) -> torch.Tensor:
    """``auc`` of every concept for every label, each on the rows where it applies."""
    result = torch.full((scores.shape[1], len(labels.names)), torch.nan).double()
    columns: dict[str, list[int]] = defaultdict(list)
    for j, target in enumerate(labels.targets):
        columns[target].append(j)
    for indices in columns.values():
        rows = labels.valid[:, indices[0]]
        if rows.sum() > 1:
            result[:, indices] = auc(scores[rows], labels.values[rows][:, indices])
    return result


@dataclass
class Evaluation:
    metrics: dict[str, float]
    concepts: list[dict[str, Any]]  # per concept: best label, AUC, activity
    labels: list[dict[str, Any]]  # per label: best concept, AUC, localisation


@torch.no_grad()
def evaluate(
    autoencoder: ConceptAutoencoder,
    model: LayeredModel,
    layer: str,
    latents: torch.Tensor,
    classes: torch.Tensor,
    labels: Labels,
    label_parts: list[int | None],
    masks: torch.Tensor,
    batch_size: int = 32,
    match_auc: float = 0.9,
) -> Evaluation:
    """Evaluate ``autoencoder`` at ``layer`` on held-out ``latents`` (``z_l``, any layout).

    ``classes`` are the true classes; ``label_parts`` gives for every label the index of
    its part in ``masks`` (``(images, parts, h, w)``, the share of each cell covered by
    the part), or None if the label has no part to localise.
    """
    device = next(model.parameters()).device
    autoencoder = autoencoder.to(device)
    n = len(latents)
    scores = torch.zeros(n, autoencoder.n_concepts, dtype=torch.float64)
    active = torch.zeros(autoencoder.n_concepts, dtype=torch.bool, device=device)
    residual = torch.zeros((), dtype=torch.float64, device=device)
    sums = squares = None
    count = 0
    correct = agree = original_correct = 0
    for start in range(0, n, batch_size):
        z = latents[start : start + batch_size].to(device).float()
        positions = to_positions(z)
        flat = positions.flatten(0, 1)
        v = autoencoder.encode(flat)
        reconstruction = autoencoder.decode(v)
        residual += (reconstruction - flat).double().pow(2).sum()
        sums = flat.double().sum(0) + (0 if sums is None else sums)
        squares = flat.double().pow(2).sum(0) + (0 if squares is None else squares)
        count += len(flat)
        active |= (v != 0).any(0)
        scores[start : start + len(z)] = v.view(len(z), -1, v.shape[1]).mean(1).cpu()
        replaced = from_positions(reconstruction.view_as(positions), z)
        predicted = model.g(replaced, layer).argmax(1).cpu()
        original = model.g(z, layer).argmax(1).cpu()
        correct += int((predicted == classes[start : start + len(z)]).sum())
        agree += int((predicted == original).sum())
        original_correct += int((original == classes[start : start + len(z)]).sum())
    assert sums is not None and squares is not None
    total = (squares - sums.pow(2) / count).sum()

    aucs = label_auc(scores, labels)
    sign = torch.ones_like(aucs)
    if autoencoder.signed:
        sign = torch.where(aucs < 0.5, -1.0, 1.0).double()
        aucs = torch.maximum(aucs, 1 - aucs)
    filled = aucs.nan_to_num(-1.0)
    best_concept = filled.argmax(0)  # per label
    best_label = filled.argmax(1)  # per concept

    inside, share = _localisation(
        autoencoder,
        latents,
        labels,
        label_parts,
        masks,
        best_concept,
        sign,
        batch_size,
        device,
    )

    label_rows: list[dict[str, Any]] = []
    for j, name in enumerate(labels.names):
        c = int(best_concept[j])
        label_rows.append(
            {
                "label": name,
                "level": labels.levels[j],
                "concept": c,
                "sign": int(sign[c, j]),
                "auc": float(aucs[c, j]),
                "inside": inside[j],
                "share": share[j],
            }
        )
    concept_rows: list[dict[str, Any]] = []
    for c in range(autoencoder.n_concepts):
        j = int(best_label[c])
        concept_rows.append(
            {
                "concept": c,
                "label": labels.names[j],
                "auc": float(aucs[c, j]),
                "active": bool(active[c]),
            }
        )

    metrics = {
        "reconstruction_r2": float(1 - residual / total),
        "accuracy": correct / n,
        "agreement": agree / n,
        "model_accuracy": original_correct / n,
        "dead_fraction": float((~active).float().mean()),
        "concepts_matched": float(
            np.mean([r["auc"] >= match_auc for r in concept_rows])
        ),
    }
    for level in dict.fromkeys(labels.levels):
        rows = [r for r in label_rows if r["level"] == level and r["auc"] == r["auc"]]
        if not rows:
            continue
        metrics[f"label_auc/{level}"] = float(np.mean([r["auc"] for r in rows]))
        metrics[f"labels_found/{level}"] = float(
            np.mean([r["auc"] >= match_auc for r in rows])
        )
        located = [r for r in rows if r["inside"] == r["inside"]]
        if located:
            metrics[f"localisation/{level}"] = float(
                np.mean([r["inside"] for r in located])
            )
            metrics[f"localisation_share/{level}"] = float(
                np.mean([r["share"] for r in located])
            )
    return Evaluation(metrics, concept_rows, label_rows)


def _localisation(
    autoencoder: ConceptAutoencoder,
    latents: torch.Tensor,
    labels: Labels,
    label_parts: list[int | None],
    masks: torch.Tensor,
    best_concept: torch.Tensor,
    sign: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> tuple[list[float], list[float]]:
    """Mean share of the best concept's mass inside the part, and the part's share."""
    located = [j for j, p in enumerate(label_parts) if p is not None]
    inside_sum = torch.zeros(len(labels.names), dtype=torch.float64)
    share_sum = torch.zeros(len(labels.names), dtype=torch.float64)
    counts = torch.zeros(len(labels.names), dtype=torch.float64)
    if located:
        concepts = best_concept[located].to(device)
        signs = sign[best_concept[located], located].float().to(device)
        parts = torch.tensor([label_parts[j] for j in located], device=device)
        size = masks.shape[-2:]
        for start in range(0, len(latents), batch_size):
            z = latents[start : start + batch_size].to(device).float()
            height, width = grid(z)
            v = autoencoder.encode(to_positions(z).flatten(0, 1))
            maps = v.view(len(z), height, width, -1).permute(0, 3, 1, 2)
            chosen = (maps[:, concepts] * signs[None, :, None, None]).relu()
            chosen = F.interpolate(chosen, size=size, mode="bilinear")
            part = masks[start : start + len(z)].to(device).float()[:, parts]
            mass = chosen.sum((2, 3))
            within = (chosen * part).sum((2, 3)) / mass.clamp(min=1e-12)
            rows = slice(start, start + len(z))
            use = (
                labels.values[rows][:, located].to(device)
                & labels.valid[rows][:, located].to(device)
                & (part.sum((2, 3)) > 0)
                & (mass > 0)
            )
            inside_sum[located] += (within * use).sum(0).double().cpu()
            share_sum[located] += (part.mean((2, 3)) * use).sum(0).double().cpu()
            counts[located] += use.sum(0).double().cpu()
    inside = (inside_sum / counts).tolist()
    share = (share_sum / counts).tolist()
    return inside, share
