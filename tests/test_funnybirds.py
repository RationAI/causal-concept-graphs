import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from PIL import Image

from ccg.data.funnybirds import (
    FOLDER,
    NUISANCE,
    PART_COLORS,
    PARTS,
    REMOVED,
    FunnyBirds,
)
from ccg.data.targets import MISSING


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
REAL_ROOT = Path("/mnt/projects/causal_concept_graphs/data")
VARIANTS = {
    "beak": [
        {"model": "beak01.glb", "color": "yellow"},
        {"model": "beak02.glb", "color": "yellow"},
    ],
    "eye": [{"model": "eye01.glb"}, {"model": "eye02.glb"}],
    "foot": [{"model": "foot01.glb"}],
    "tail": [
        {"model": "tail01.glb", "color": "red"},
        {"model": "tail01.glb", "color": "blue"},
    ],
    "wing": [{"model": "wing01.glb", "color": "red"}],
}
CLASSES: list[dict[str, Any]] = [
    {"class_idx": 0, "parts": {"beak": 0, "eye": 0, "foot": 0, "tail": 0, "wing": 0}},
    {"class_idx": 1, "parts": {"beak": 1, "eye": 1, "foot": 0, "tail": 1, "wing": 0}},
]


def _params(class_idx: int, removed: tuple[str, ...] = ()) -> dict[str, Any]:
    params: dict[str, Any] = {"class_idx": class_idx, "bg_objects": "0,3,"}
    params |= {name: float(class_idx) for name in NUISANCE}
    for part, variant in CLASSES[class_idx]["parts"].items():
        for key, value in VARIANTS[part][variant].items():
            params[f"{part}_{key}"] = "placeholder" if part in removed else value
    return params


def _png(path: Path, color: tuple[int, int, int] = (0, 0, 0)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (8, 8), (*color, 255)).save(path)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """Four training images (the last misses its tail) and two test images."""
    folder = tmp_path / FOLDER
    folder.mkdir()
    (folder / "parts.json").write_text(json.dumps(VARIANTS))
    (folder / "classes.json").write_text(json.dumps(CLASSES))
    train = [_params(0), _params(0), _params(1), _params(1, removed=("tail",))]
    test = [_params(0), _params(1)]
    for mode, params in (("train", train), ("test", test)):
        (folder / f"dataset_{mode}.json").write_text(json.dumps(params))
        for i, p in enumerate(params):
            name = f"{p['class_idx']}/{i:06d}"
            _png(folder / mode / f"{name}.png", (10 * i, 0, 0))
            part_map = Image.new("RGBA", (8, 8), (0, 0, 0, 255))
            part_map.putpixel((0, 0), (*PART_COLORS["eye"][1], 255))
            part_map.putpixel((1, 0), (*PART_COLORS["tail"][0], 255))
            part_map.save(_mkdir(folder / f"{mode}_part_map" / f"{name}.png"))
    _png(folder / "test_interventions/1/000001/body_beak_foot_wing.png", (1, 2, 3))
    _png(
        folder / "test_interventions/1/000001/background_interventions/1.png", (4, 5, 6)
    )
    return tmp_path


def _mkdir(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def test_concepts_are_part_variants(root: Path) -> None:
    dataset = FunnyBirds(root, "test")
    assert dataset.concept_names[:3] == [
        "beak::beak01_yellow",
        "beak::beak02_yellow",
        "eye::eye01",
    ]
    assert dataset.concept_names[5:7] == ["tail::tail01_red", "tail::tail01_blue"]
    assert dataset.variants[1].tolist() == list(CLASSES[1]["parts"].values())
    assert dataset.concepts[1].tolist() == [0, 1, 0, 1, 1, 0, 1, 1]
    assert torch.equal(dataset.class_variants[dataset.labels], dataset.variants)


def test_removed_part_has_no_concept(root: Path) -> None:
    dataset = FunnyBirds(root, "train", val_fraction=0.0)
    assert dataset.variants[3, PARTS.index("tail")] == REMOVED
    assert dataset.concepts[3, 5:7].sum() == 0
    assert dataset.concepts[3].sum() == len(PARTS) - 1


def test_concept_targets(root: Path) -> None:
    dataset = FunnyBirds(root, "train", val_fraction=0.0)
    targets = dataset.concept_targets()
    assert targets["present/tail"].values.tolist() == [1, 1, 1, 0]
    # tail variants: tail01 red, tail01 blue -> one shape, two colours
    assert targets["shape/tail"].values.tolist() == [0, 0, 0, MISSING]
    assert targets["colour/tail"].values.tolist() == [0, 0, 1, MISSING]
    assert targets["variant/tail"].kind == "categorical"
    assert "shape/beak" not in targets  # one colour: shape is the variant
    names = dataset.target_value_names()
    assert names["variant/tail"] == ["tail01_red", "tail01_blue"]
    assert names["shape/tail"] == ["tail01"]
    assert names["colour/tail"] == ["red", "blue"]
    assert "colour/beak" not in names
    assert targets["class"].values.tolist() == [0, 0, 1, 1]  # the beak tells
    assert "camera_pitch" not in targets  # an angle: probed as sin and cos
    pitch = torch.tensor([0.0, 0.0, 1.0, 1.0])
    assert torch.allclose(targets["camera_pitch/sin"].values, pitch.sin())
    assert torch.allclose(targets["camera_pitch/cos"].values, pitch.cos())
    assert targets["camera_distance"].values.tolist() == [0, 0, 1, 1]
    assert targets["background_objects"].values.tolist() == [2] * 4
    dataset.variants[3, PARTS.index("beak")] = REMOVED
    dataset.variants[3, PARTS.index("eye")] = REMOVED
    assert dataset.concept_targets()["class"].values[3] == MISSING  # ambiguous
    assert dataset.visible_parts(0).tolist() == [False, True, False, True, False]


def test_splits(root: Path) -> None:
    train = FunnyBirds(root, "train", val_fraction=0.25, seed=0)
    val = FunnyBirds(root, "val", val_fraction=0.25, seed=0)
    assert sorted([*train.indices, *val.indices]) == [0, 1, 2, 3]
    assert len(val) == 1
    assert len(FunnyBirds(root, "test")) == 2


def test_items_masks_and_interventions(root: Path) -> None:
    dataset = FunnyBirds(root, "test", transform=np.asarray)
    image, label, _ = dataset[1]
    assert image.shape == (8, 8, 3)
    assert image[0, 0].tolist() == [10, 0, 0]
    assert label == 1
    masks = dataset.part_masks(1)
    assert masks.shape == (len(PARTS), 8, 8)
    assert masks.sum(dim=(1, 2)).tolist() == [0, 1, 0, 1, 0]
    assert dataset.intervention(1, ["eye", "tail"])[0, 0].tolist() == [1, 2, 3]
    assert dataset.background_intervention(1, 1)[0, 0].tolist() == [4, 5, 6]
    assert dataset.background_objects(1) == 2
    with pytest.raises(ValueError, match="test split"):
        FunnyBirds(root, "train").intervention(0, ["beak"])


def test_data_config_composes() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(config_name="base", overrides=["+data=funnybirds"])
    assert config.data.root == config.data_path


@pytest.mark.skipif(
    not (REAL_ROOT / FOLDER).exists(), reason="FunnyBirds is not downloaded"
)
def test_real_data() -> None:
    test = FunnyBirds(REAL_ROOT, "test")
    assert len(test) == 500
    assert len(test.concept_names) == 26
    assert torch.equal(test.class_variants[test.labels], test.variants)
    assert (test.concepts.sum(dim=1) == len(PARTS)).all()
    visible = torch.stack([test.part_masks(i).any(dim=(1, 2)) for i in range(20)])
    assert visible.any(dim=0).all()  # parts can be hidden in single images
