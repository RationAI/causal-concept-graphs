"""Labels of known concepts, as targets for probes and concept evaluation."""

from dataclasses import dataclass
from typing import Literal

import torch


Kind = Literal["binary", "categorical", "regression"]
MISSING = -1  # categorical label of an example the concept does not apply to


@dataclass(frozen=True)
class Target:
    """One known concept over a dataset's examples.

    ``values`` is ``(n,)``: 0/1 floats for ``binary``, class indices (``MISSING`` where
    the concept does not apply, e.g. the colour of a removed part) for ``categorical``,
    floats for ``regression``.
    """

    values: torch.Tensor
    kind: Kind

    @property
    def classes(self) -> int:
        """Number of output units a probe needs."""
        if self.kind == "categorical":
            return int(self.values.max()) + 1
        return 1

    def subset(self, indices: torch.Tensor) -> "Target":
        return Target(self.values[indices], self.kind)
