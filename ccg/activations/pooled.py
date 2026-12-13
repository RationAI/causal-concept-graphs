"""Pooled layer activations: one vector per image and layer.

Feature maps ``(batch, channels, height, width)`` and token sequences ``(batch, tokens,
dim)`` are pooled to ``(batch, dim)``, which is what image-level probes need. Pooling:

- ``mean``: mean over positions; for token sequences over the patch tokens, without the
  class token.
- ``cls``: the class token of a token sequence (ViT); not defined for feature maps.

Vectors (e.g. VGG's ``fc6``) are kept as they are by ``mean``.
"""

from collections.abc import Iterable, Sequence
from typing import Literal

import torch

from ccg.models.layered import LayeredModel


Pooling = Literal["mean", "cls"]


def pool(z: torch.Tensor, pooling: Pooling) -> torch.Tensor | None:
    """``z_l`` pooled to ``(batch, dim)``, or None if the pooling does not apply."""
    if z.ndim == 2:
        return z if pooling == "mean" else None
    if z.ndim == 4:
        return z.mean(dim=(2, 3)) if pooling == "mean" else None
    if z.ndim == 3:
        return z[:, 1:].mean(dim=1) if pooling == "mean" else z[:, 0]
    raise ValueError(f"cannot pool a latent of shape {tuple(z.shape)}")


def feature_name(layer: str, pooling: Pooling) -> str:
    return f"{layer}/{pooling}"


@torch.no_grad()
def pooled_latents(
    model: LayeredModel,
    images: Iterable[torch.Tensor],
    layers: Sequence[str],
    poolings: Sequence[Pooling] = ("mean",),
) -> dict[str, torch.Tensor]:
    """Pooled ``z_l`` of every image for each layer and pooling, ``(images, dim)``.

    Keys are ``feature_name(layer, pooling)`` in layer order, only for the poolings that
    apply; values are float16 on the CPU. All layers come from one forward pass.
    """
    device = next(model.parameters()).device
    chunks: dict[str, list[torch.Tensor]] = {}
    for batch in images:
        latents = model.latents(batch.to(device), layers)
        for layer in layers:
            for pooling in poolings:
                pooled = pool(latents[layer], pooling)
                if pooled is not None:
                    name = feature_name(layer, pooling)
                    chunks.setdefault(name, []).append(pooled.half().cpu())
    return {name: torch.cat(parts) for name, parts in chunks.items()}
