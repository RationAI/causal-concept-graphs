"""Ground-truth causal effects of the FunnyBirds parts on a released model.

Every test image is rendered again without each subset of its five parts (32 renders,
the empty subset being the original image). Removing a part is a hard intervention on
the input, so the change of the model's output is the part's causal effect on it, the
reference that concept graphs of the model should recover.

Logged to MLflow: accuracy on the originals, per part the mean drop of the true class
logit and probability and the rate of changed predictions when that part alone is
removed, and every logit as ``part_effects.npz`` (``logits`` of shape
``(images, subsets, classes)``, ``labels``, ``subsets`` as removed part names joined
with ``+``) for later analysis. Run it for every model:

    uv run python -m ccg.experiments.funnybirds_part_effects -m \
        +experiment=funnybirds_part_effects \
        model=funnybirds_resnet50,funnybirds_vgg16,funnybirds_vit_b_16
"""

import tempfile
from itertools import combinations
from pathlib import Path

import hydra
import mlflow
import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_tensor

from ccg.data.funnybirds import PARTS, FunnyBirds
from ccg.models.layered import LayeredModel


SUBSETS = [s for k in range(len(PARTS) + 1) for s in combinations(PARTS, k)]


class Interventions(Dataset[torch.Tensor]):
    """All part-removal renders of one test image, ``(subsets, 3, H, W)``."""

    def __init__(self, test: FunnyBirds) -> None:
        self.test = test

    def __len__(self) -> int:
        return len(self.test)

    def __getitem__(self, i: int) -> torch.Tensor:
        original = self.test[i][0]
        renders = [self.test.intervention(i, s) for s in SUBSETS[1:]]
        return torch.stack([original, *renders])


@torch.no_grad()
def intervention_logits(
    model: LayeredModel, test: FunnyBirds, batch_size: int, workers: int
) -> torch.Tensor:
    """Logits of every test image under every part subset removed."""
    device = next(model.parameters()).device
    loader = DataLoader(Interventions(test), batch_size=batch_size, num_workers=workers)
    logits = []
    for batch in loader:
        flat = batch.flatten(0, 1).to(device)
        logits.append(model(flat).reshape(*batch.shape[:2], -1).cpu())
    return torch.cat(logits)


def single_part_effects(
    logits: torch.Tensor, labels: torch.Tensor
) -> dict[str, dict[str, float]]:
    """Per part: mean drop of the true logit and probability, prediction change rate."""
    rows = torch.arange(len(labels))
    true_logit = logits[rows, :, labels]  # (images, subsets)
    true_prob = logits.softmax(-1)[rows, :, labels]
    predicted = logits.argmax(-1)
    effects = {}
    for part in PARTS:
        s = SUBSETS.index((part,))
        effects[part] = {
            "logit_drop": float((true_logit[:, 0] - true_logit[:, s]).mean()),
            "prob_drop": float((true_prob[:, 0] - true_prob[:, s]).mean()),
            "flip_rate": float((predicted[:, 0] != predicted[:, s]).float().mean()),
        }
    return effects


@hydra.main(config_path="../../configs", config_name="base", version_base=None)
def main(config: DictConfig) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model: LayeredModel = hydra.utils.instantiate(config.model).to(device)
    test = FunnyBirds(Path(config.data_path), "test", transform=to_tensor)
    mlflow.set_experiment(config.metadata.experiment_name)
    with mlflow.start_run(
        run_name=config.metadata.run_name, description=config.metadata.description
    ):
        mlflow.log_params(
            {"model": config.model.architecture, "batch_size": config.batch_size}
        )
        logits = intervention_logits(model, test, config.batch_size, config.workers)
        labels = test.labels
        mlflow.log_metric(
            "accuracy", float((logits[:, 0].argmax(-1) == labels).float().mean())
        )
        for part, values in single_part_effects(logits, labels).items():
            for name, value in values.items():
                mlflow.log_metric(f"{name}/{part}", value)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "part_effects.npz"
            np.savez_compressed(
                path,
                logits=logits.numpy(),
                labels=labels.numpy(),
                subsets=np.array(["+".join(s) for s in SUBSETS]),
            )
            mlflow.log_artifact(str(path))


if __name__ == "__main__":
    main()
