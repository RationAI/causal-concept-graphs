"""Models as compositions of named layers.

A model is written as in the notes (extended setting: layers),

    z_0 = x,  z_l = g_l(z_{l-1})  (l = 1, ..., L),  y = g_out(z_L),

with ``h_l = g_l ∘ ... ∘ g_1`` and ``h_{l→l'} = g_{l'} ∘ ... ∘ g_{l+1}``. Every layer
boundary is a candidate latent space ``Z_l``; which of them concepts are read from is
the experiment's choice. The single-latent setting ``f = g ∘ h`` is one layer ``l``:
``h = h_l`` and ``g = g_out ∘ h_{l→L}``.
"""

from collections.abc import Iterable, Sequence

import torch
from torch import nn


INPUT = "input"  # the name of z_0 = x


class LayeredModel(nn.Module):
    """``f = g_out ∘ g_L ∘ ... ∘ g_1`` with named layers ``g_l``.

    The layers share their parameters with the model they were taken from.
    """

    def __init__(
        self, layers: Sequence[tuple[str, nn.Module]], output: nn.Module
    ) -> None:
        super().__init__()
        names = [name for name, _ in layers]
        if len(set(names)) != len(names) or INPUT in names:
            raise ValueError(f"layer names must be unique and not {INPUT!r}")
        self.layer_names = names
        self.layers = nn.ModuleList(module for _, module in layers)
        self.output = output

    def _index(self, layer: str) -> int:
        """Position of ``z_layer``: 0 for the input, ``l`` for layer ``l``."""
        if layer == INPUT:
            return 0
        if layer not in self.layer_names:
            raise KeyError(f"unknown layer {layer!r}; layers: {self.layer_names}")
        return self.layer_names.index(layer) + 1

    def h_between(self, z: torch.Tensor, source: str, target: str) -> torch.Tensor:
        """``h_{source→target}(z)``; the source may be ``INPUT``."""
        start, stop = self._index(source), self._index(target)
        if start > stop:
            raise ValueError(f"{target!r} comes before {source!r}")
        for layer in self.layers[start:stop]:
            z = layer(z)
        return z

    def h(self, x: torch.Tensor, layer: str) -> torch.Tensor:
        """``h_l(x) = z_l``."""
        return self.h_between(x, INPUT, layer)

    def g(self, z: torch.Tensor, layer: str) -> torch.Tensor:
        """``g_out ∘ h_{l→L}(z)``: the logits from ``z_l``."""
        return self.output(self.h_between(z, layer, self.layer_names[-1]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.g(x, INPUT)

    def latents(
        self, x: torch.Tensor, layers: Iterable[str]
    ) -> dict[str, torch.Tensor]:
        """``z_l`` for several layers in one pass, stopping at the deepest."""
        wanted = set(layers)
        stop = max((self._index(layer) for layer in wanted), default=0)
        result = {INPUT: x} if INPUT in wanted else {}
        z = x
        for i, (name, layer) in enumerate(
            zip(self.layer_names, self.layers, strict=True), start=1
        ):
            if i > stop:
                break
            z = layer(z)
            if name in wanted:
                result[name] = z
        return result
