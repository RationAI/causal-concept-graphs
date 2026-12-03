from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from PIL import Image

from ccg.data.cub import (
    CBM_ATTRIBUTES,
    CUB,
    FOLDER,
    class_attributes,
    frequent_attributes,
    load_annotations,
    split_indices,
)


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
REAL_ROOT = Path("/mnt/projects/causal_concept_graphs/data")
N_ATTRIBUTES = 312


def _write(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def cub_root(tmp_path: Path) -> Path:
    """Two classes, four train and two test images; attribute 1 is the class."""
    folder = tmp_path / FOLDER
    images, labels, splits, attributes = [], [], [], []
    for image_id in range(1, 7):
        label = 1 if image_id <= 3 else 2
        path = f"{label:03d}.Bird_{label}/bird_{image_id}.jpg"
        (folder / "images" / path).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 6)).save(folder / "images" / path)
        images.append(f"{image_id} {path}")
        labels.append(f"{image_id} {label}")
        splits.append(f"{image_id} {int(image_id not in (3, 6))}")
        for attribute in range(1, N_ATTRIBUTES + 1):
            present = int(attribute == 1 and label == 1)
            attributes.append(f"{image_id} {attribute} {present} 4 0.0")
    # Image 2 hides attribute 1, which then must not vote; one line has an extra column.
    attributes[N_ATTRIBUTES] = f"2 1 0 {1} 0 0.0"
    _write(folder / "images.txt", images)
    _write(folder / "image_class_labels.txt", labels)
    _write(folder / "train_test_split.txt", splits)
    _write(folder / "classes.txt", ["1 001.Bird_1", "2 002.Bird_2"])
    _write(
        folder / "attributes/attributes.txt",
        [f"{j} has_part::value_{j}" for j in range(1, N_ATTRIBUTES + 1)],
    )
    _write(folder / "attributes/image_attribute_labels.txt", attributes)
    return tmp_path


def test_load_annotations(cub_root: Path) -> None:
    annotations = load_annotations(cub_root / FOLDER)
    assert annotations.labels.tolist() == [0, 0, 0, 1, 1, 1]
    assert annotations.is_train.tolist() == [True, True, False, True, True, False]
    assert annotations.attributes.shape == (6, N_ATTRIBUTES)
    assert annotations.attributes[:, 0].tolist() == [1, 0, 1, 0, 0, 0]
    assert annotations.certainties[1, 0] == 1


def test_splits_partition_official_train(cub_root: Path) -> None:
    annotations = load_annotations(cub_root / FOLDER)
    train = split_indices(annotations, "train", 0.25, seed=0)
    val = split_indices(annotations, "val", 0.25, seed=0)
    test = split_indices(annotations, "test", 0.25, seed=0)
    assert len(val) == 1
    assert sorted([*train, *val]) == [0, 1, 3, 4]
    assert test.tolist() == [2, 5]
    assert np.array_equal(val, split_indices(annotations, "val", 0.25, seed=0))


def test_class_attributes_skip_not_visible(cub_root: Path) -> None:
    annotations = load_annotations(cub_root / FOLDER)
    per_class = class_attributes(annotations, np.flatnonzero(annotations.is_train))
    assert per_class[:, 0].tolist() == [1, 0]
    assert per_class[:, 1:].sum() == 0
    assert frequent_attributes(per_class, min_classes=1).tolist() == [0]


def test_cbm_attributes() -> None:
    assert len(CBM_ATTRIBUTES) == 112
    assert list(CBM_ATTRIBUTES) == sorted(set(CBM_ATTRIBUTES))
    assert CBM_ATTRIBUTES[-1] < N_ATTRIBUTES


@pytest.mark.parametrize("concepts", ["raw", "cbm"])
def test_dataset_items(cub_root: Path, concepts: str) -> None:
    dataset = CUB(cub_root, "test", transform=np.asarray, concepts=concepts)  # type: ignore[arg-type]
    image, label, values = dataset[1]
    assert len(dataset) == 2
    assert image.shape == (6, 8, 3)
    assert label == 1
    assert values.dtype == torch.float32
    assert len(values) == len(dataset.concept_names)


def test_data_config_composes() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(config_name="base", overrides=["+data=cub"])
    assert config.data.root == config.data_path


@pytest.mark.skipif(not (REAL_ROOT / FOLDER).exists(), reason="CUB is not downloaded")
def test_cbm_selection_close_on_real_data() -> None:
    """The selection rule nearly reproduces CBM; the rest is their split."""
    annotations = load_annotations(REAL_ROOT / FOLDER)
    assert len(annotations.labels) == 11788
    assert annotations.attributes.shape[1] == N_ATTRIBUTES
    per_class = class_attributes(annotations, np.flatnonzero(annotations.is_train))
    selected = set(frequent_attributes(per_class).tolist())
    assert len(selected ^ set(CBM_ATTRIBUTES)) <= 10
