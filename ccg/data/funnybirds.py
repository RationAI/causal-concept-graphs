"""FunnyBirds (Hesse et al., ICCV 2023): synthetic birds rendered from known parts.

Every bird has five parts (beak, eye, foot, tail, wing), each one of a few variants of
shape and colour, and a class is a fixed combination of variants. The concepts are the
part variants, one-hot per part; a part removed from an image has no variant set. About
40 % of the training images miss some parts, which the released models learned with a
multi-label objective (every class with all remaining parts is a valid target).

The test split comes with rendered interventions: the bird with subsets of its parts
removed, and with single background objects removed. Every image also keeps its render
parameters (camera, light, background objects) and a part map. A concept says that a
part is in the scene; the part map shows whether it is visible (tails are hidden in
about 12 % of the test images, eyes in about 1 %).

The dataset lives in ``data_path`` of the project folder. Download it once per cluster:

    uv run python -m ccg.data.funnybirds
"""

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image
from torch.utils.data import Dataset

from ccg.data.download import download_archive
from ccg.data.splits import Split, train_or_val
from ccg.data.targets import MISSING, Target


URL = "https://download.visinf.tu-darmstadt.de/data/funnybirds/FunnyBirds.zip"
MD5 = "5440e8e2786c245fb0da0a27aab50d92"
FOLDER = "FunnyBirds"
PARTS = ("beak", "eye", "foot", "tail", "wing")
REMOVED = -1
# Part map colours (RGB) of each part's instances, from the official loader.
PART_COLORS = {
    "beak": ((255, 255, 0),),
    "eye": ((255, 255, 253), (255, 255, 254)),
    "foot": ((255, 0, 1), (255, 0, 2)),
    "tail": ((0, 0, 255),),
    "wing": ((0, 255, 1), (0, 255, 2)),
}
# Render parameters that vary (the light distance is fixed).
NUISANCE = (
    "camera_distance",
    "camera_pitch",
    "camera_roll",
    "light_pitch",
    "light_roll",
)
# Nuisance factors that are angles, uniform over [0, 2π).
ANGLES = ("camera_pitch", "camera_roll", "light_pitch", "light_roll")


def download(root: Path) -> Path:
    """Download and extract FunnyBirds into ``root`` unless it is there."""
    return download_archive(URL, MD5, Path(root) / FOLDER, FOLDER)


def _read_json(path: Path) -> Any:
    with path.open() as file:
        return json.load(file)


def part_variants(
    params: dict[str, Any], variants: dict[str, list[dict[str, str]]]
) -> list[int]:
    """Variant index of each part in ``PARTS`` from render parameters, or ``REMOVED``."""
    indices = []
    for part in PARTS:
        if params[f"{part}_model"] == "placeholder":
            indices.append(REMOVED)
            continue
        spec = {key: params[f"{part}_{key}"] for key in variants[part][0]}
        indices.append(variants[part].index(spec))
    return indices


def variant_name(part: str, variant: dict[str, str]) -> str:
    """Concept name of a part variant, e.g. ``tail::tail02_red``."""
    name = variant["model"].removesuffix(".glb")
    return (
        f"{part}::{name}_{variant['color']}"
        if "color" in variant
        else f"{part}::{name}"
    )


class FunnyBirds(Dataset[tuple[Any, int, torch.Tensor]]):
    """FunnyBirds images with their class and part-variant concepts.

    Items are ``(image, class, concepts)``, the image (RGB, 256 x 256) after
    ``transform``. ``train`` and ``val`` come from the official training images, ``test``
    is the official test set of 500 images, the only one with interventions.
    """

    def __init__(
        self,
        root: Path,
        split: Split,
        transform: Callable[[Image.Image], Any] | None = None,
        val_fraction: float = 0.1,
        seed: int = 42,
    ) -> None:
        self.folder = Path(root) / FOLDER
        self.mode = "test" if split == "test" else "train"
        self.transform = transform
        variants = _read_json(self.folder / "parts.json")
        classes = sorted(
            _read_json(self.folder / "classes.json"), key=lambda c: c["class_idx"]
        )
        params = _read_json(self.folder / f"dataset_{self.mode}.json")
        everything = np.arange(len(params))
        self.indices = (
            everything
            if split == "test"
            else train_or_val(everything, split, val_fraction, seed)
        )
        self.params = [params[i] for i in self.indices]
        self.labels = torch.tensor([p["class_idx"] for p in self.params])
        self.variants = torch.tensor([part_variants(p, variants) for p in self.params])
        self.class_variants = torch.tensor(
            [[c["parts"][part] for part in PARTS] for c in classes]
        )
        self.concept_names = [
            variant_name(part, v) for part in PARTS for v in variants[part]
        ]
        self.concepts = self._one_hot([len(variants[part]) for part in PARTS])
        self.part_specs: dict[str, list[dict[str, str]]] = variants

    def _one_hot(self, sizes: list[int]) -> torch.Tensor:
        concepts = torch.zeros(len(self.indices), sum(sizes))
        offsets = np.cumsum([0, *sizes[:-1]])
        for j, offset in enumerate(offsets):
            rows = torch.nonzero(self.variants[:, j] != REMOVED).squeeze(1)
            concepts[rows, int(offset) + self.variants[rows, j]] = 1
        return concepts

    def __len__(self) -> int:
        return len(self.indices)

    def _path(self, kind: str, i: int) -> Path:
        return self.folder / kind / str(int(self.labels[i])) / f"{self.indices[i]:06d}"

    def _image(self, path: Path) -> Any:
        image: Any = Image.open(path).convert("RGB")  # drops the alpha channel
        return image if self.transform is None else self.transform(image)

    def __getitem__(self, i: int) -> tuple[Any, int, torch.Tensor]:
        image = self._image(self._path(self.mode, i).with_suffix(".png"))
        return image, int(self.labels[i]), self.concepts[i]

    def part_masks(self, i: int) -> torch.Tensor:
        """Pixel masks of the parts in ``PARTS`` order, ``(5, 256, 256)`` booleans."""
        path = self._path(f"{self.mode}_part_map", i).with_suffix(".png")
        colors = np.asarray(Image.open(path).convert("RGB"))
        masks = [
            np.any(
                [np.all(colors == color, axis=-1) for color in PART_COLORS[part]],
                axis=0,
            )
            for part in PARTS
        ]
        return torch.from_numpy(np.stack(masks))

    def visible_parts(self, i: int) -> torch.Tensor:
        """Whether each part in ``PARTS`` has visible pixels in image ``i``."""
        return self.part_masks(i).any(dim=(1, 2))

    def concept_targets(self) -> dict[str, Target]:
        """Labels for every level of the concept hierarchy, from the render parameters.

        ``present/<part>``; ``shape/<part>`` and ``colour/<part>`` for the parts whose
        variants combine several shapes and colours (tail, wing; for the other parts
        both equal the variant); ``variant/<part>``; ``class``, ``MISSING`` where the
        remaining parts fit several classes; and the nuisance factors
        (``NUISANCE`` and ``background_objects``) as regression targets, the angles
        as ``<angle>/sin`` and ``<angle>/cos`` so that no wrap-around at 2π is needed.
        Shapes,
        colours and variants of removed parts are ``MISSING``. Visibility needs the part
        maps; see ``visible_parts``.
        """
        targets = {}
        for p, part in enumerate(PARTS):
            variant = self.variants[:, p]
            present = variant != REMOVED
            targets[f"present/{part}"] = Target(present.float(), "binary")
            specs = self.part_specs[part]
            if len({spec.get("color") for spec in specs}) > 1:
                for key, level in (("model", "shape"), ("color", "colour")):
                    values = [spec[key] for spec in specs]
                    unique = list(dict.fromkeys(values))
                    lookup = torch.tensor([unique.index(v) for v in values])
                    labels = torch.where(present, lookup[variant.clamp(min=0)], MISSING)
                    targets[f"{level}/{part}"] = Target(labels, "categorical")
            targets[f"variant/{part}"] = Target(variant.clone(), "categorical")
        known = (self.variants != REMOVED)[:, None]
        matches = (self.class_variants[None] == self.variants[:, None]) | ~known
        identifiable = matches.all(-1).sum(-1) == 1
        targets["class"] = Target(
            torch.where(identifiable, self.labels, MISSING), "categorical"
        )
        for name in NUISANCE:
            factor = torch.tensor([float(p[name]) for p in self.params])
            if name in ANGLES:
                targets[f"{name}/sin"] = Target(factor.sin(), "regression")
                targets[f"{name}/cos"] = Target(factor.cos(), "regression")
            else:
                targets[name] = Target(factor, "regression")
        counts = torch.tensor(
            [float(self.background_objects(i)) for i in range(len(self))]
        )
        targets["background_objects"] = Target(counts, "regression")
        return targets

    def target_value_names(self) -> dict[str, list[str]]:
        """Names of the values of the categorical part targets of ``concept_targets``.

        ``variant/<part>``: the variant without the part prefix, e.g. ``tail02_red``;
        ``shape/<part>`` and ``colour/<part>``: the model file and the colour.
        """
        names = {}
        for part in PARTS:
            specs = self.part_specs[part]
            names[f"variant/{part}"] = [
                variant_name(part, spec).partition("::")[2] for spec in specs
            ]
            if len({spec.get("color") for spec in specs}) > 1:
                for key, level in (("model", "shape"), ("color", "colour")):
                    values = dict.fromkeys(spec[key] for spec in specs)
                    names[f"{level}/{part}"] = [
                        str(v).removesuffix(".glb") for v in values
                    ]
        return names

    def intervention(self, i: int, removed: Iterable[str]) -> Any:
        """The test image ``i`` re-rendered without the ``removed`` parts."""
        kept = sorted(set(PARTS) - set(removed))
        return self._image(self._intervention_folder(i) / f"body_{'_'.join(kept)}.png")

    def background_intervention(self, i: int, background_object: int) -> Any:
        """The test image ``i`` re-rendered without one background object."""
        folder = self._intervention_folder(i) / "background_interventions"
        return self._image(folder / f"{background_object}.png")

    def background_objects(self, i: int) -> int:
        """Number of background objects in image ``i``."""
        return len([o for o in str(self.params[i]["bg_objects"]).split(",") if o])

    def _intervention_folder(self, i: int) -> Path:
        if self.mode != "test":
            raise ValueError("only the test split has interventions")
        return self._path("test_interventions", i)


@hydra.main(config_path="../../configs", config_name="base", version_base=None)
def main(config: DictConfig) -> None:
    print(download(Path(config.data_path)))


if __name__ == "__main__":
    main()
