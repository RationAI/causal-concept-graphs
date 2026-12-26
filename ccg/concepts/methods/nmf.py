"""NMF: non-negative concepts of non-negative latents (as in ICE and CRAFT).

``z ≈ v B`` with ``v ≥ 0`` and a non-negative basis ``B`` (``n_concepts x dim``).
``D(v) = v B``; ``E(z)`` is the non-negative least-squares fit of ``z`` on the fixed
basis. Both are solved by Lee-Seung multiplicative updates on the GPU. Needs ``z ≥ 0``,
e.g. post-ReLU feature maps of a CNN (semi-NMF lifts this for the ViT later).
"""

from typing import Any, Self

import torch

from ccg.concepts.methods.base import ConceptAutoencoder


EPS = 1e-8


class NMF(ConceptAutoencoder):
    basis: torch.Tensor

    def __init__(
        self,
        n_concepts: int,
        iterations: int = 300,
        encode_iterations: int = 100,
        seed: int = 0,
    ) -> None:
        super().__init__(n_concepts)
        self.iterations = iterations
        self.encode_iterations = encode_iterations
        self.seed = seed

    def arguments(self) -> dict[str, Any]:
        return {
            **super().arguments(),
            "iterations": self.iterations,
            "encode_iterations": self.encode_iterations,
            "seed": self.seed,
        }

    def fit(self, z: torch.Tensor) -> Self:
        z = z.float()
        if z.min() < 0:
            raise ValueError("NMF needs non-negative latents")
        generator = torch.Generator(z.device).manual_seed(self.seed)
        scale = (z.mean() / self.n_concepts).sqrt()
        v = scale * torch.rand(
            len(z), self.n_concepts, generator=generator, device=z.device
        )
        basis = scale * torch.rand(
            self.n_concepts, z.shape[1], generator=generator, device=z.device
        )
        for _ in range(self.iterations):
            basis *= (v.T @ z) / ((v.T @ v) @ basis + EPS)
            v *= (z @ basis.T) / (v @ (basis @ basis.T) + EPS)
        # unit-norm atoms, so activations are comparable across concepts
        basis /= basis.norm(dim=1, keepdim=True) + EPS
        self.register_buffer("basis", basis)
        return self

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        z = z.float().clamp(min=0)
        gram = self.basis @ self.basis.T
        projected = z @ self.basis.T
        v = projected.clamp(min=0) / (gram.diagonal() + EPS)
        for _ in range(self.encode_iterations):
            v *= projected / (v @ gram + EPS)
        return v

    def decode(self, v: torch.Tensor) -> torch.Tensor:
        return v @ self.basis
