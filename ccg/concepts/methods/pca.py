"""PCA: the top principal directions as concepts.

``E(z) = U_k^T (z - μ)``, ``D(v) = U_k v + μ`` with orthonormal ``U_k``, so ``E ∘ D`` is
the identity and R1 holds exactly (RQ1 notes, Table "methods"). The linear control for
the other methods. Activations are signed.
"""

from typing import ClassVar, Self

import torch

from ccg.concepts.methods.base import ConceptAutoencoder


class PCA(ConceptAutoencoder):
    signed: ClassVar[bool] = True
    mean: torch.Tensor
    components: torch.Tensor

    def fit(self, z: torch.Tensor) -> Self:
        z = z.float()
        mean = z.mean(0)
        centred = z - mean
        covariance = (centred.T @ centred).double() / (len(z) - 1)
        _, vectors = torch.linalg.eigh(covariance)  # ascending eigenvalues
        components = vectors[:, -self.n_concepts :].flip(1).T.float()
        self.register_buffer("mean", mean)
        self.register_buffer("components", components.contiguous())
        return self

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        return (z.float() - self.mean) @ self.components.T

    def decode(self, v: torch.Tensor) -> torch.Tensor:
        return v @ self.components + self.mean
