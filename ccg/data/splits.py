"""Splits shared by the datasets."""

from typing import Literal

import numpy as np


Split = Literal["train", "val", "test"]


def train_or_val(
    train: np.ndarray, split: Literal["train", "val"], val_fraction: float, seed: int
) -> np.ndarray:
    """Indices of ``split`` when validation is a seeded subset of the official train."""
    size = round(val_fraction * len(train))
    val = np.sort(np.random.default_rng(seed).choice(train, size, replace=False))
    return val if split == "val" else np.setdiff1d(train, val)
