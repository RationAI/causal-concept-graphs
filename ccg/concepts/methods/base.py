"""The interface shared by every concept extraction method.

A concept autoencoder ``A = (E, D)`` maps a latent ``z`` (one position of ``z_l``, a
vector of ``dim`` channels) to concept activations ``v = E(z)`` with ``n_concepts``
coordinates and back to ``D(v)``; the residual is ``ε(z) = z - D(E(z))``. Methods work on
rows: ``z`` is ``(n, dim)`` and ``v`` is ``(n, n_concepts)``. ``fit`` learns the
dictionary from a sample of positions; parameters are created there, since ``dim`` is
only known from the data.
"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Self

import torch
from torch import nn


class ConceptAutoencoder(nn.Module, ABC):
    """``A = (E, D)`` on the positions of one latent space."""

    #: Whether concept activations can be negative (then a concept and its negation
    #: are the same direction, and evaluations may flip its sign).
    signed: ClassVar[bool] = False

    def __init__(self, n_concepts: int) -> None:
        super().__init__()
        self.n_concepts = n_concepts

    @abstractmethod
    def fit(self, z: torch.Tensor) -> Self:
        """Learn the dictionary from positions ``z`` of shape ``(n, dim)``."""

    @abstractmethod
    def encode(self, z: torch.Tensor) -> torch.Tensor:
        """``E(z)``: concept activations ``(n, n_concepts)``."""

    @abstractmethod
    def decode(self, v: torch.Tensor) -> torch.Tensor:
        """``D(v)``: latents ``(n, dim)``."""

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """The reconstruction ``D(E(z))``."""
        return self.decode(self.encode(z))

    def checkpoint(self) -> dict[str, Any]:
        """Everything ``restore`` needs: the class, its arguments and the tensors."""
        return {
            "class": f"{type(self).__module__}.{type(self).__qualname__}",
            "arguments": self.arguments(),
            "state": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }

    def arguments(self) -> dict[str, Any]:
        """Constructor arguments, stored in the checkpoint."""
        return {"n_concepts": self.n_concepts}

    def restore(self, state: dict[str, torch.Tensor]) -> Self:
        """Set the fitted tensors (created by ``fit``) from a ``state_dict``."""
        for name, value in state.items():
            if name in self._parameters:
                self._parameters[name] = nn.Parameter(value)
            else:
                self._buffers[name] = value
        return self


def restore(checkpoint: dict[str, Any]) -> ConceptAutoencoder:
    """Rebuild a fitted autoencoder from ``ConceptAutoencoder.checkpoint()``."""
    module, _, name = checkpoint["class"].rpartition(".")
    cls = getattr(__import__(module, fromlist=[name]), name)
    autoencoder: ConceptAutoencoder = cls(**checkpoint["arguments"])
    return autoencoder.restore(checkpoint["state"]).eval()
