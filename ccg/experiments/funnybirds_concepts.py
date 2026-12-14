"""Concepts of several layers of a released FunnyBirds model, by several methods.

For every layer in ``layers``, every method in ``methods`` (PCA, NMF, TopK SAE) and
every dictionary size in ``sizes``, a concept autoencoder ``A = (E, D)`` is fitted on
positions of ``z_l`` (``positions_per_image`` random positions of ``n_fit`` train
images) and evaluated on all positions of ``n_eval`` val images with
``ccg.concepts.evaluation``: reconstruction, fidelity of ``f_A``, AUC against every
binary label of the concept hierarchy (presence, visibility, shape, colour, variant)
and localisation against the part masks.

Logged to MLflow: a parent run per model and a nested run per (layer, method, size)
with its metrics, ``concepts.csv``, ``labels.csv`` and the fitted dictionary
(``dictionary/<layer>-<method>-<size>.pt``, a large artifact, also cached on the
mount); ``summary.csv`` in the parent run. Run it with

    uv run python -m ccg.experiments.funnybirds_concepts +experiment=funnybirds_concepts
"""

import csv
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import hydra
import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

from ccg.activations.spatial import full_latents, sampled_positions
from ccg.artifacts import log_large_artifact
from ccg.concepts.evaluation import binary_labels, evaluate
from ccg.data.funnybirds import PARTS, FunnyBirds
from ccg.data.targets import Target
from ccg.experiments.funnybirds_probes import sample


if TYPE_CHECKING:
    from ccg.concepts.methods.base import ConceptAutoencoder
    from ccg.models.layered import LayeredModel


class Images(Dataset[torch.Tensor]):
    def __init__(self, data: FunnyBirds, indices: np.ndarray) -> None:
        self.data, self.indices = data, indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, k: int) -> torch.Tensor:
        image: torch.Tensor = self.data[int(self.indices[k])][0]
        return image


class Masks(Dataset[torch.Tensor]):
    """Part masks pooled to ``size x size``: the share of each cell covered by a part."""

    def __init__(self, data: FunnyBirds, indices: np.ndarray, size: int) -> None:
        self.data, self.indices, self.size = data, indices, size

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, k: int) -> torch.Tensor:
        masks = self.data.part_masks(int(self.indices[k])).float()
        return F.adaptive_avg_pool2d(masks, self.size).half()


def images(
    data: FunnyBirds, indices: np.ndarray, batch_size: int, workers: int
) -> Iterator[torch.Tensor]:
    yield from DataLoader(
        Images(data, indices), batch_size=batch_size, num_workers=workers
    )


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@hydra.main(config_path="../../configs", config_name="base", version_base=None)
def main(config: DictConfig) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model: LayeredModel = hydra.utils.instantiate(config.model).to(device)
    layers = list(config.layers) if config.layers else model.layer_names
    root = Path(config.data_path)

    fit_data, fit_indices = sample(root, "train", config.n_fit, config.seed)
    fit = sampled_positions(
        model,
        images(fit_data, fit_indices, config.batch_size, config.workers),
        layers,
        config.positions_per_image,
        config.seed,
    )
    data, indices = sample(root, "val", config.n_eval, config.seed)
    held = full_latents(
        model, images(data, indices, config.batch_size, config.workers), layers
    )
    masks = torch.cat(
        list(
            DataLoader(
                Masks(data, indices, config.mask_size),
                batch_size=config.batch_size,
                num_workers=config.workers,
            )
        )
    )
    selected = torch.from_numpy(indices)
    targets = {
        name: target.subset(selected)
        for name, target in data.concept_targets().items()
        if target.kind != "regression" and name != "class"
    }
    for p, part in enumerate(PARTS):
        visible = (masks[:, p] > 0).flatten(1).any(1).float()
        targets[f"visible/{part}"] = Target(visible, "binary")
    labels = binary_labels(targets, data.target_value_names())
    label_parts = [
        PARTS.index(part) if (part := t.partition("/")[2]) in PARTS else None
        for t in labels.targets
    ]
    classes = data.labels[selected]

    mlflow.set_experiment(config.metadata.experiment_name)
    summary = []
    with mlflow.start_run(
        run_name=config.metadata.run_name, description=config.metadata.description
    ):
        mlflow.log_params(
            {
                "model": config.model.architecture,
                "layers": ",".join(layers),
                "methods": ",".join(config.methods),
                "sizes": ",".join(map(str, config.sizes)),
                "n_fit": len(fit_indices),
                "positions_per_image": config.positions_per_image,
                "n_eval": len(indices),
            }
        )
        mlflow.log_dict(
            {
                name: OmegaConf.to_container(method, resolve=True)
                for name, method in config.methods.items()
            },
            "methods.json",
        )
        for step, layer in enumerate(layers):
            z = fit[layer].to(device).float()
            for method, method_config in config.methods.items():
                for size in config.sizes:
                    autoencoder: ConceptAutoencoder = hydra.utils.instantiate(
                        method_config, n_concepts=size
                    )
                    autoencoder = autoencoder.to(device).fit(z)
                    result = evaluate(
                        autoencoder,
                        model,
                        layer,
                        held[layer],
                        classes,
                        labels,
                        label_parts,
                        masks,
                        config.eval_batch_size,
                        config.match_auc,
                    )
                    name = f"{layer}-{method}-{size}"
                    with mlflow.start_run(run_name=name, nested=True):
                        mlflow.log_params(
                            {
                                "layer": layer,
                                "layer_index": step,
                                "method": method,
                                "n_concepts": size,
                            }
                        )
                        mlflow.log_metrics(result.metrics)
                        with tempfile.TemporaryDirectory() as tmp:
                            folder = Path(tmp)
                            write_csv(result.concepts, folder / "concepts.csv")
                            write_csv(result.labels, folder / "labels.csv")
                            mlflow.log_artifact(str(folder / "concepts.csv"))
                            mlflow.log_artifact(str(folder / "labels.csv"))
                            path = folder / f"{name}.pt"
                            torch.save(autoencoder.checkpoint(), path)
                            log_large_artifact(path, config.project_path, "dictionary")
                    summary.append(
                        {
                            "layer": layer,
                            "layer_index": step,
                            "method": method,
                            "n_concepts": size,
                            **result.metrics,
                        }
                    )
            del z
            if device == "cuda":
                torch.cuda.empty_cache()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.csv"
            columns = list(dict.fromkeys(k for row in summary for k in row))
            write_csv([{k: row.get(k) for k in columns} for row in summary], path)
            mlflow.log_artifact(str(path))


if __name__ == "__main__":
    main()
