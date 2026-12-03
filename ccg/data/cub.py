"""CUB-200-2011: 200 bird species annotated with 312 binary attributes.

The attributes are the known concepts. ``concepts="raw"`` gives the per-image annotations
as published; ``concepts="cbm"`` gives the 112 class-level attributes of Concept
Bottleneck Models (Koh et al., 2020), denoised by a majority vote within each class over
the training images.

The dataset lives in ``data_path`` of the project folder. Download it once per cluster:

    uv run python -m ccg.data.cub
"""

import hashlib
import tarfile
import tempfile
import urllib.request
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

Split = Literal["train", "val", "test"]
Concepts = Literal["raw", "cbm"]


def download(root: Path) -> Path:
    """Download and extract CUB into ``root`` unless it is there; return its folder."""
    target = Path(root) / FOLDER
    if (target / "images.txt").exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".tmp-") as tmp:
        archive = Path(tmp) / "CUB_200_2011.tgz"
        md5 = hashlib.md5()
        # The server rejects urllib's default user agent.
        request = urllib.request.Request(URL, headers={"User-Agent": "ccg-download"})
        with urllib.request.urlopen(request) as response, archive.open("wb") as file:
            while chunk := response.read(1 << 20):
                md5.update(chunk)
                file.write(chunk)
        if md5.hexdigest() != MD5:
            raise RuntimeError(f"CUB archive has MD5 {md5.hexdigest()}, expected {MD5}")
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        extracted = Path(tmp) / FOLDER
        names = Path(tmp) / "attributes.txt"  # the archive keeps it outside the folder
        if names.exists():
            names.rename(extracted / "attributes" / "attributes.txt")
        extracted.rename(target)
    return target


@dataclass(frozen=True)
class CUBAnnotations:
    """Annotations of all images, in the order of ``images.txt``."""

    image_paths: list[str]  # relative to ``images/``
    labels: np.ndarray  # (n,) zero-based class
    is_train: np.ndarray  # (n,) official train/test split
    attributes: np.ndarray  # (n, 312) is present
    certainties: np.ndarray  # (n, 312) certainty id
    class_names: list[str]
    attribute_names: list[str]


def _columns(path: Path) -> list[list[str]]:
    return [line.split() for line in path.read_text().splitlines() if line.strip()]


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
    return CUBAnnotations(
        image_paths=[path for _, path in images],
        labels=labels,
        is_train=is_train,
        attributes=attributes,
        certainties=certainties,
        class_names=[name for _, name in _columns(folder / "classes.txt")],
        attribute_names=attribute_names,
    )


def split_indices(
    annotations: CUBAnnotations, split: Split, val_fraction: float, seed: int
) -> np.ndarray:
    """Image indices of a split; validation is a seeded subset of the official train."""
    if split == "test":
        return np.flatnonzero(~annotations.is_train)
    train = np.flatnonzero(annotations.is_train)
    size = round(val_fraction * len(train))
    val = np.sort(np.random.default_rng(seed).choice(train, size, replace=False))
    return val if split == "val" else np.setdiff1d(train, val)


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

    Items are ``(image, class, concepts)``, the image after ``transform``.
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
