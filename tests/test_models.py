from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from hydra import compose, initialize_config_dir
from torch import nn
from torchvision.models import resnet50, vgg16
from torchvision.transforms.functional import to_tensor

from ccg.data.funnybirds import FOLDER as DATA_FOLDER
from ccg.data.funnybirds import FunnyBirds
from ccg.models.architectures import (
    VisionTransformer,
    layered_resnet,
    layered_vgg,
    layered_vit,
)
from ccg.models.funnybirds import CHECKPOINTS, FOLDER, load
from ccg.models.layered import INPUT, LayeredModel


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
PROJECT = Path("/mnt/projects/causal_concept_graphs")


@pytest.fixture
def toy() -> LayeredModel:
    torch.manual_seed(0)
    layers = [(name, nn.Sequential(nn.Linear(4, 4), nn.ReLU())) for name in "abc"]
    return LayeredModel(layers, nn.Linear(4, 2))


def test_compositions(toy: LayeredModel) -> None:
    x = torch.randn(5, 4)
    z_a = toy.h(x, "a")
    assert torch.allclose(toy.h_between(z_a, "a", "c"), toy.h(x, "c"))
    assert torch.allclose(toy.g(z_a, "a"), toy(x))
    assert torch.allclose(toy.g(toy.h(x, "c"), "c"), toy(x))
    assert torch.equal(toy.h_between(z_a, "a", "a"), z_a)
    assert torch.equal(toy.h(x, INPUT), x)


def test_latents_in_one_pass(toy: LayeredModel) -> None:
    x = torch.randn(5, 4)
    latents = toy.latents(x, ["b", "a", INPUT])
    assert set(latents) == {INPUT, "a", "b"}
    for name in ("a", "b"):
        assert torch.allclose(latents[name], toy.h(x, name))
    assert toy.latents(x, []) == {}


def test_layer_errors(toy: LayeredModel) -> None:
    with pytest.raises(KeyError, match="unknown layer"):
        toy.h(torch.randn(1, 4), "d")
    with pytest.raises(ValueError, match="comes before"):
        toy.h_between(torch.randn(1, 4), "c", "a")
    with pytest.raises(ValueError, match="unique"):
        LayeredModel([("a", nn.Identity()), ("a", nn.Identity())], nn.Identity())


@pytest.mark.parametrize(
    ("make", "split", "size", "n_layers"),
    [
        (lambda: resnet50(num_classes=50), layered_resnet, 64, 17),
        (lambda: vgg16(num_classes=50), layered_vgg, 64, 15),
        (
            lambda: VisionTransformer(50, embed_dim=32, depth=4, heads=4),
            layered_vit,
            256,
            5,
        ),
    ],
)
def test_architectures_match_their_model(
    make: Callable[[], nn.Module],
    split: Callable[[Any], LayeredModel],
    size: int,
    n_layers: int,
) -> None:
    torch.manual_seed(0)
    model = make().eval()
    layered = split(model)
    x = torch.rand(2, 3, size, size)
    with torch.no_grad():
        assert torch.allclose(layered(x), model(x), atol=1e-5)
        middle = layered.layer_names[n_layers // 2]
        assert torch.allclose(
            layered.g(layered.h(x, middle), middle), model(x), atol=1e-5
        )
    assert len(layered.layer_names) == n_layers


def test_layer_names() -> None:
    assert layered_resnet(resnet50()).layer_names[:3] == [
        "stem",
        "layer1.0",
        "layer1.1",
    ]
    assert layered_vgg(vgg16()).layer_names[-4:] == ["conv5_2", "conv5_3", "fc6", "fc7"]
    vit = VisionTransformer(num_classes=50)
    assert layered_vit(vit).layer_names[-1] == "block11"
    keys = set(vit.state_dict())
    assert {"cls_token", "patch_embed.proj.weight", "blocks.11.attn.qkv.bias"} <= keys


def test_model_configs_compose() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(config_name="base", overrides=["+model=funnybirds_resnet50"])
    assert config.model.root == config.models_path
    assert config.model.architecture in CHECKPOINTS


@pytest.mark.skipif(
    not (PROJECT / "models" / FOLDER / CHECKPOINTS["resnet50"][0]).exists()
    or not (PROJECT / "data" / DATA_FOLDER).exists(),
    reason="the FunnyBirds checkpoints or data are not downloaded",
)
def test_released_resnet() -> None:
    model = load(PROJECT / "models", "resnet50")
    test = FunnyBirds(PROJECT / "data", "test", transform=to_tensor)
    indices = list(range(0, 500, 25))
    x = torch.stack([test[i][0] for i in indices])
    with torch.no_grad():
        predicted = model(x).argmax(1)
    assert (predicted == test.labels[indices]).float().mean() >= 0.95
