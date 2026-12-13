"""CUB-200-2011: 200 bird species annotated with 312 binary attributes.

The attributes are the known concepts. ``concepts="raw"`` gives the per-image annotations
as published; ``concepts="cbm"`` gives the 112 class-level attributes of Concept
Bottleneck Models (Koh et al., 2020), denoised by a majority vote within each class over
the training images.

Beyond the concepts, every image has the certainty of each attribute annotation, the
pixel locations of 15 bird parts (with visibility) and a bounding box of the bird, all
in the coordinates of the original image (``transform`` does not move them).

The dataset lives in ``data_path`` of the project folder. Download it once per cluster:

    uv run python -m ccg.data.cub
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import hydra
import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image
from torch.utils.data import Dataset

from ccg.data.download import download_archive
from ccg.data.splits import Split, train_or_val


URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"
MD5 = "97eceeb196236b17998738112f37df78"
FOLDER = "CUB_200_2011"
NOT_VISIBLE = 1  # certainty ids: 1 not visible, 2 guessing, 3 probably, 4 definitely

# Zero-based indices of the 112 attributes kept by Koh et al. (2020), as published (and
# used by CEM): present in at least 10 classes after the class-level majority vote. The
# selection depends on their random train split; `frequent_attributes` on the official
# train split keeps 109, differing in 9 attributes.
CBM_ATTRIBUTES = (
    1, 4, 6, 7, 10, 14, 15, 20, 21, 23, 25, 29, 30, 35, 36, 38, 40, 44, 45, 50, 51, 53,
    54, 56, 57, 59, 63, 64, 69, 70, 72, 75, 80, 84, 90, 91, 93, 99, 101, 106, 110, 111,
    116, 117, 119, 125, 126, 131, 132, 134, 145, 149, 151, 152, 153, 157, 158, 163, 164,
    168, 172, 178, 179, 181, 183, 187, 188, 193, 194, 196, 198, 202, 203, 208, 209, 211,
    212, 213, 218, 220, 221, 225, 235, 236, 238, 239, 240, 242, 243, 244, 249, 253, 254,
    259, 260, 262, 268, 274, 277, 283, 289, 292, 293, 294, 298, 299, 304, 305, 308, 309,
    310, 311,
)  # fmt: skip

Concepts = Literal["raw", "cbm"]


def download(root: Path) -> Path:
    """Download and extract CUB into ``root`` unless it is there; return its folder."""

    def move_attribute_names(tmp: Path) -> None:
        # The archive keeps the attribute names outside the dataset folder.
        names = tmp / "attributes.txt"
        if names.exists():
            names.rename(tmp / FOLDER / "attributes" / "attributes.txt")

    return download_archive(URL, MD5, Path(root) / FOLDER, FOLDER, move_attribute_names)


@dataclass(frozen=True)
class CUBAnnotations:
    """Annotations of all images, in the order of ``images.txt``."""

    image_paths: list[str]  # relative to ``images/``
    labels: np.ndarray  # (n,) zero-based class
    is_train: np.ndarray  # (n,) official train/test split
    attributes: np.ndarray  # (n, 312) is present
    certainties: np.ndarray  # (n, 312) certainty id
    part_locations: np.ndarray  # (n, 15, 2) pixel (x, y) of each part
    part_visible: np.ndarray  # (n, 15) the part is visible and located
    bounding_boxes: np.ndarray  # (n, 4) pixel (x, y, width, height) of the bird
    class_attribute_percentages: np.ndarray  # (200, 312) % of class images with it
    class_names: list[str]
    attribute_names: list[str]
    part_names: list[str]


def _columns(path: Path) -> list[list[str]]:
    return [line.split() for line in path.read_text().splitlines() if line.strip()]


def _names(path: Path) -> list[str]:
    """Names from ``<id> <name>`` lines; part names contain spaces."""
    return [line.split(maxsplit=1)[1] for line in path.read_text().splitlines() if line]


def load_annotations(folder: Path) -> CUBAnnotations:
    """Read the annotation files of an extracted CUB folder."""
    folder = Path(folder)
    images = _columns(folder / "images.txt")
    index = {int(image_id): i for i, (image_id, _) in enumerate(images)}
    labels = np.zeros(len(images), dtype=np.int64)
    for image_id, label in _columns(folder / "image_class_labels.txt"):
        labels[index[int(image_id)]] = int(label) - 1
    is_train = np.zeros(len(images), dtype=bool)
    for image_id, train in _columns(folder / "train_test_split.txt"):
        is_train[index[int(image_id)]] = train == "1"
    attribute_names = [
        name for _, name in _columns(folder / "attributes/attributes.txt")
    ]
    attributes = np.zeros((len(images), len(attribute_names)), dtype=np.uint8)
    certainties = np.zeros_like(attributes)
    # A few lines carry an extra column, so only the first four are read.
    for row in _columns(folder / "attributes/image_attribute_labels.txt"):
        i, j = index[int(row[0])], int(row[1]) - 1
        attributes[i, j] = int(row[2])
        certainties[i, j] = int(row[3])
    part_names = _names(folder / "parts/parts.txt")
    part_locations = np.zeros((len(images), len(part_names), 2), dtype=np.float32)
    part_visible = np.zeros((len(images), len(part_names)), dtype=bool)
    for image_id, part, x, y, visible in _columns(folder / "parts/part_locs.txt"):
        i, j = index[int(image_id)], int(part) - 1
        part_locations[i, j] = float(x), float(y)
        part_visible[i, j] = visible == "1"
    bounding_boxes = np.zeros((len(images), 4), dtype=np.float32)
    for image_id, *box in _columns(folder / "bounding_boxes.txt"):
        bounding_boxes[index[int(image_id)]] = [float(v) for v in box]
    percentages = np.loadtxt(
        folder / "attributes/class_attribute_labels_continuous.txt", ndmin=2
    )
    return CUBAnnotations(
        image_paths=[path for _, path in images],
        labels=labels,
        is_train=is_train,
        attributes=attributes,
        certainties=certainties,
        part_locations=part_locations,
        part_visible=part_visible,
        bounding_boxes=bounding_boxes,
        class_attribute_percentages=percentages.astype(np.float32),
        class_names=_names(folder / "classes.txt"),
        attribute_names=attribute_names,
        part_names=part_names,
    )


def split_indices(
    annotations: CUBAnnotations, split: Split, val_fraction: float, seed: int
) -> np.ndarray:
    """Image indices of a split; validation is a seeded subset of the official train."""
    if split == "test":
        return np.flatnonzero(~annotations.is_train)
    return train_or_val(np.flatnonzero(annotations.is_train), split, val_fraction, seed)


def class_attributes(annotations: CUBAnnotations, indices: np.ndarray) -> np.ndarray:
    """Class-level attributes, ``(classes, attributes)``, by majority vote as in CBM.

    An absent attribute marked not visible does not vote; ties count as present.
    """
    labels = annotations.labels[indices]
    present = annotations.attributes[indices].astype(bool)
    absent = ~present & (annotations.certainties[indices] != NOT_VISIBLE)
    shape = (len(annotations.class_names), len(annotations.attribute_names))
    votes_present, votes_absent = np.zeros(shape), np.zeros(shape)
    np.add.at(votes_present, labels, present)
    np.add.at(votes_absent, labels, absent)
    return (votes_present >= votes_absent).astype(np.uint8)


def frequent_attributes(class_level: np.ndarray, min_classes: int = 10) -> np.ndarray:
    """Attributes present in at least ``min_classes`` classes (the CBM selection)."""
    return np.flatnonzero(class_level.sum(axis=0) >= min_classes)


class CUB(Dataset[tuple[Any, int, torch.Tensor]]):
    """CUB images with their class and concept labels.

    Items are ``(image, class, concepts)``, the image after ``transform``. The other
    annotations of the split's images are attributes: ``certainties`` of the selected
    attributes (of the image's own annotation, also for ``cbm``), ``part_locations``,
    ``part_visible`` and ``bounding_boxes`` in original image pixels.
    """

    def __init__(
        self,
        root: Path,
        split: Split,
        transform: Callable[[Image.Image], Any] | None = None,
        concepts: Concepts = "raw",
        val_fraction: float = 0.2,
        seed: int = 42,
    ) -> None:
        self.folder = Path(root) / FOLDER
        self.transform = transform
        annotations = load_annotations(self.folder)
        indices = split_indices(annotations, split, val_fraction, seed)
        if concepts == "raw":
            selected = np.arange(len(annotations.attribute_names))
            values = annotations.attributes[indices]
        else:
            train = split_indices(annotations, "train", val_fraction, seed)
            selected = np.array(CBM_ATTRIBUTES)
            per_class = class_attributes(annotations, train)[:, selected]
            values = per_class[annotations.labels[indices]]
        self.image_paths = [annotations.image_paths[i] for i in indices]
        self.labels = torch.from_numpy(annotations.labels[indices])
        self.concepts = torch.from_numpy(values.astype(np.float32))
        self.class_names = annotations.class_names
        self.concept_names = [annotations.attribute_names[j] for j in selected]
        self.certainties = torch.from_numpy(
            annotations.certainties[np.ix_(indices, selected)]
        )
        self.part_names = annotations.part_names
        self.part_locations = torch.from_numpy(annotations.part_locations[indices])
        self.part_visible = torch.from_numpy(annotations.part_visible[indices])
        self.bounding_boxes = torch.from_numpy(annotations.bounding_boxes[indices])

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, i: int) -> tuple[Any, int, torch.Tensor]:
        image: Any = Image.open(self.folder / "images" / self.image_paths[i])
        image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[i]), self.concepts[i]


@hydra.main(config_path="../../configs", config_name="base", version_base=None)
def main(config: DictConfig) -> None:
    print(download(Path(config.data_path)))


if __name__ == "__main__":
    main()
