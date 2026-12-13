"""Where is each level of the FunnyBirds concept hierarchy linearly readable?

For a released model, pooled latents ``z_l`` of every layer (one forward pass) are
probed for every level of the hierarchy: part presence and visibility, shape and colour
(tail, wing), variant, class, and the nuisance factors (camera, light, background
objects). Probes are trained on ``n_train`` images of the train split and scored on
``n_test`` images of the val split, both of which include images with removed parts.

Logged to MLflow:

- ``<pooling>/<target>`` per layer as the metric's step (layer index from 0), so MLflow
  plots each concept across depth;
- ``<pooling>/level/<level>``: the mean over the parts of a level (e.g. ``variant``);
- ``baseline/<target>``: the majority label (R² of the mean for regression);
- ``probes.csv`` with every score and the layer order.

Run it for every model:

    uv run python -m ccg.experiments.funnybirds_probes -m +experiment=funnybirds_probes \
        model=funnybirds_resnet50,funnybirds_vgg16,funnybirds_vit_b_16
"""

import csv
import tempfile
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

import hydra
import mlflow
import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_tensor

from ccg.activations.pooled import Pooling, feature_name, pooled_latents
from ccg.data.funnybirds import PARTS, FunnyBirds
from ccg.data.splits import Split
from ccg.data.targets import Target
from ccg.models.layered import LayeredModel
from ccg.probes import baseline_scores, fit_probes


class ImagesAndVisibility(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Images of a subset with the visibility of each part."""

    def __init__(self, data: FunnyBirds, indices: np.ndarray) -> None:
        self.data, self.indices = data, indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        i = int(self.indices[k])
        return self.data[i][0], self.data.visible_parts(i)


def sample(
    root: Path, split: Split, size: int, seed: int
) -> tuple[FunnyBirds, np.ndarray]:
    data = FunnyBirds(root, split, transform=to_tensor, seed=seed)
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(data), min(size, len(data)), replace=False))
    return data, indices


def features_and_targets(
    model: LayeredModel,
    data: FunnyBirds,
    indices: np.ndarray,
    layers: Sequence[str],
    poolings: Sequence[Pooling],
    batch_size: int,
    workers: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Target]]:
    """Pooled latents of the subset and its concept targets, visibility included."""
    loader = DataLoader(
        ImagesAndVisibility(data, indices), batch_size=batch_size, num_workers=workers
    )
    visible: list[torch.Tensor] = []

    def images() -> Iterator[torch.Tensor]:
        for batch, parts in loader:
            visible.append(parts)
            yield batch

    features = pooled_latents(model, images(), layers, poolings)
    selected = torch.from_numpy(indices)
    targets = {n: t.subset(selected) for n, t in data.concept_targets().items()}
    seen = torch.cat(visible).float()
    for p, part in enumerate(PARTS):
        targets[f"visible/{part}"] = Target(seen[:, p], "binary")
    return features, targets


def level_means(scores: dict[str, float]) -> dict[str, float]:
    """Mean score of every level with one target per part, e.g. ``variant``."""
    levels = defaultdict(list)
    for name, score in scores.items():
        level, _, part = name.partition("/")
        if part in PARTS:
            levels[level].append(score)
    return {level: float(np.mean(values)) for level, values in levels.items()}


@hydra.main(config_path="../../configs", config_name="base", version_base=None)
def main(config: DictConfig) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model: LayeredModel = hydra.utils.instantiate(config.model).to(device)
    layers = list(config.layers) if config.layers else model.layer_names
    poolings: list[Pooling] = list(config.poolings)
    root = Path(config.data_path)
    splits = {
        "train": sample(root, "train", config.n_train, config.seed),
        "test": sample(root, "val", config.n_test, config.seed),
    }
    extracted = {
        name: features_and_targets(
            model, data, indices, layers, poolings, config.batch_size, config.workers
        )
        for name, (data, indices) in splits.items()
    }
    (train_x, train_t), (test_x, test_t) = extracted["train"], extracted["test"]

    mlflow.set_experiment(config.metadata.experiment_name)
    with mlflow.start_run(
        run_name=config.metadata.run_name, description=config.metadata.description
    ):
        mlflow.log_params(
            {
                "model": config.model.architecture,
                "layers": ",".join(layers),
                "poolings": ",".join(poolings),
                "n_train": len(train_t["class"].values),
                "n_test": len(test_t["class"].values),
                **{f"probe.{k}": v for k, v in config.probe.items()},
            }
        )
        for name, score in baseline_scores(train_t, test_t).items():
            mlflow.log_metric(f"baseline/{name}", score)
        rows = []
        for step, layer in enumerate(layers):
            for pooling in poolings:
                feature = feature_name(layer, pooling)
                if feature not in train_x:
                    continue
                scores = fit_probes(
                    train_x[feature].to(device),
                    train_t,
                    test_x[feature].to(device),
                    test_t,
                    **config.probe,
                )
                for name, score in {
                    **scores,
                    **{f"level/{k}": v for k, v in level_means(scores).items()},
                }.items():
                    mlflow.log_metric(f"{pooling}/{name}", score, step=step)
                rows += [(step, layer, pooling, n, s) for n, s in scores.items()]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "probes.csv"
            with path.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["step", "layer", "pooling", "target", "score"])
                writer.writerows(rows)
            mlflow.log_artifact(str(path))


if __name__ == "__main__":
    main()
