"""Spatial layer activations: one vector per position of ``z_l``.

Concepts are fitted on positions, not on pooled images, so that they can be localised.
A latent is turned into ``(batch, positions, dim)`` and back:

- feature maps ``(batch, dim, height, width)``: every pixel of the map;
- token sequences ``(batch, tokens, dim)`` (ViT): the patch tokens on their square grid;
  the class token is not a position and stays unchanged on the way back;
- vectors ``(batch, dim)`` (e.g. VGG's ``fc6``): a single position.
"""

from collections.abc import Iterable, Sequence

import torch

from ccg.models.layered import LayeredModel


def grid(z: torch.Tensor) -> tuple[int, int]:
    """Height and width of the positions of ``z``."""
    if z.ndim == 4:
        return z.shape[2], z.shape[3]
    if z.ndim == 3:
        side = round((z.shape[1] - 1) ** 0.5)
        if side * side != z.shape[1] - 1:
            raise ValueError(f"{z.shape[1] - 1} patch tokens do not form a square")
        return side, side
    if z.ndim == 2:
        return 1, 1
    raise ValueError(f"no positions in a latent of shape {tuple(z.shape)}")


def to_positions(z: torch.Tensor) -> torch.Tensor:
    """``z`` as ``(batch, positions, dim)``, positions in row-major grid order."""
    grid(z)  # validates the shape
    if z.ndim == 4:
        return z.flatten(2).transpose(1, 2)
    if z.ndim == 3:
        return z[:, 1:]
    return z[:, None]


def from_positions(positions: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Inverse of ``to_positions``, in the layout of ``like`` (its class token kept)."""
    if like.ndim == 4:
        return positions.transpose(1, 2).reshape(like.shape)
    if like.ndim == 3:
        return torch.cat([like[:, :1], positions], dim=1)
    return positions[:, 0]


@torch.no_grad()
def sampled_positions(
    model: LayeredModel,
    images: Iterable[torch.Tensor],
    layers: Sequence[str],
    per_image: int,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """A random sample of ``per_image`` positions of every image, ``(n, dim)`` per layer.

    Layers with fewer positions keep all of them. Values are float16 on the CPU; all
    layers come from one forward pass per batch.
    """
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(seed)
    chunks: dict[str, list[torch.Tensor]] = {layer: [] for layer in layers}
    for batch in images:
        latents = model.latents(batch.to(device), layers)
        for layer in layers:
            positions = to_positions(latents[layer])
            count = positions.shape[1]
            if per_image < count:
                order = torch.rand(len(positions), count, generator=generator)
                chosen = order.argsort(1)[:, :per_image].to(device)
                positions = positions.gather(
                    1, chosen[..., None].expand(-1, -1, positions.shape[2])
                )
            chunks[layer].append(positions.flatten(0, 1).half().cpu())
    return {layer: torch.cat(parts) for layer, parts in chunks.items()}


@torch.no_grad()
def full_latents(
    model: LayeredModel, images: Iterable[torch.Tensor], layers: Sequence[str]
) -> dict[str, torch.Tensor]:
    """``z_l`` of every image in its own layout, float16 on the CPU, per layer."""
    device = next(model.parameters()).device
    chunks: dict[str, list[torch.Tensor]] = {layer: [] for layer in layers}
    for batch in images:
        latents = model.latents(batch.to(device), layers)
        for layer in layers:
            chunks[layer].append(latents[layer].half().cpu())
    return {layer: torch.cat(parts) for layer, parts in chunks.items()}
