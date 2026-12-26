"""TopK sparse autoencoder (Gao et al., 2024).

``E(z) = TopK(W_e (z/s - b_d) + b_e)`` keeps the ``k`` largest pre-activations (and only
positive ones), ``D(v) = s (W_d v + b_d)`` with unit-norm decoder atoms. ``s`` scales the
inputs to a mean norm of ``√dim``, so the learning rate does not depend on the layer.
The sparsity is set directly by ``k``, no L1 coefficient is tuned. Trained with Adam on
the mean squared error.
"""

from typing import Any, Self

import torch
from torch import nn

from ccg.concepts.methods.base import ConceptAutoencoder


class TopKSAE(ConceptAutoencoder):
    scale: torch.Tensor

    def __init__(
        self,
        n_concepts: int,
        k: int = 8,
        epochs: int = 20,
        batch_size: int = 4096,
        lr: float = 3e-4,
        seed: int = 0,
    ) -> None:
        super().__init__(n_concepts)
        self.k = min(k, n_concepts)
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed

    def arguments(self) -> dict[str, Any]:
        return {
            **super().arguments(),
            "k": self.k,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "seed": self.seed,
        }

    def fit(self, z: torch.Tensor) -> Self:
        z = z.float()
        dim = z.shape[1]
        generator = torch.Generator(z.device).manual_seed(self.seed)
        self.register_buffer("scale", z.norm(dim=1).mean() / dim**0.5)
        x = z / self.scale
        decoder = torch.randn(
            self.n_concepts, dim, generator=generator, device=z.device
        )
        decoder /= decoder.norm(dim=1, keepdim=True)
        self.W_d = nn.Parameter(decoder)
        self.W_e = nn.Parameter(decoder.T.clone())
        self.b_e = nn.Parameter(torch.zeros(self.n_concepts, device=z.device))
        self.b_d = nn.Parameter(x.mean(0))
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        for _ in range(self.epochs):
            order = torch.randperm(len(x), generator=generator, device=z.device)
            for batch in x[order].split(self.batch_size):
                reconstruction = self._decode(self._encode(batch))
                loss = (reconstruction - batch).pow(2).sum(1).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    self.W_d.div_(self.W_d.norm(dim=1, keepdim=True))
        return self.requires_grad_(False)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = (x - self.b_d) @ self.W_e + self.b_e
        top = pre.topk(self.k, dim=1)
        return torch.zeros_like(pre).scatter(1, top.indices, top.values.relu())

    def _decode(self, v: torch.Tensor) -> torch.Tensor:
        return v @ self.W_d + self.b_d

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        return self._encode(z.float() / self.scale)

    def decode(self, v: torch.Tensor) -> torch.Tensor:
        return self._decode(v) * self.scale
