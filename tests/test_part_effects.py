import json
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from torch import nn
from torchvision.transforms.functional import to_tensor

from ccg.data.funnybirds import FOLDER, PARTS, FunnyBirds
from ccg.experiments.funnybirds_part_effects import (
    SUBSETS,
    intervention_logits,
    single_part_effects,
)
from ccg.models.layered import LayeredModel
from tests.test_funnybirds import CLASSES, VARIANTS, _params, _png


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_subsets() -> None:
    assert len(SUBSETS) == 2 ** len(PARTS)
    assert SUBSETS[0] == ()
    assert SUBSETS[1 : 1 + len(PARTS)] == [(p,) for p in PARTS]


def test_single_part_effects() -> None:
    logits = torch.zeros(2, len(SUBSETS), 3)
    logits[:, :, 0] = 2.0  # class 0 wins unless the beak is removed
    beak = SUBSETS.index(("beak",))
    logits[:, beak, 0] = -1.0
    effects = single_part_effects(logits, torch.tensor([0, 0]))
    assert effects["beak"]["logit_drop"] == pytest.approx(3.0)
    assert effects["beak"]["flip_rate"] == 1.0
    assert effects["eye"] == {"logit_drop": 0.0, "prob_drop": 0.0, "flip_rate": 0.0}


def test_intervention_logits(tmp_path: Path) -> None:
    folder = tmp_path / FOLDER
    folder.mkdir()
    (folder / "parts.json").write_text(json.dumps(VARIANTS))
    (folder / "classes.json").write_text(json.dumps(CLASSES))
    (folder / "dataset_test.json").write_text(json.dumps([_params(0), _params(1)]))
    for i, label in enumerate((0, 1)):
        _png(folder / f"test/{label}/{i:06d}.png", (200, 0, 0))
        for s in SUBSETS[1:]:
            kept = "_".join(sorted(set(PARTS) - set(s)))
            _png(folder / f"test_interventions/{label}/{i:06d}/body_{kept}.png")
    test = FunnyBirds(tmp_path, "test", transform=to_tensor)
    linear = nn.Linear(3 * 8 * 8, 1)
    with torch.no_grad():
        linear.weight.zero_()
        linear.bias.zero_()
        linear.weight[0, : 8 * 8] = 1 / 64  # the mean of the red channel
    model = LayeredModel([("flat", nn.Flatten(1))], linear)
    logits = intervention_logits(model, test, batch_size=2, workers=0)
    assert logits.shape == (2, len(SUBSETS), 1)
    assert logits[:, 0, 0].tolist() == pytest.approx([200 / 255] * 2)
    assert logits[:, 1:].abs().max() == 0


@pytest.mark.parametrize("model", ["resnet50", "vgg16", "vit_b_16"])
def test_experiment_config_composes(model: str) -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(
            config_name="base",
            overrides=[
                "+experiment=funnybirds_part_effects",
                f"model=funnybirds_{model}",
            ],
        )
    assert config.model.architecture == model
    assert config.metadata.run_name == f"funnybirds-part-effects-{model}"
