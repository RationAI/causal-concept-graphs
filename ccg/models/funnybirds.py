"""The models released with FunnyBirds (Hesse et al., ICCV 2023), split into layers.

ResNet-50, VGG16 and ViT-B/16, trained by the authors on FunnyBirds (50 classes) with
the multi-label objective; their best test accuracies are 99.8, 99.4 and 98.0 %. They
take the images as ``ToTensor`` gives them, in [0, 1] without normalisation, at
256 x 256; the ViT resizes them to 224 x 224 itself.

The checkpoints live in ``models_path`` of the project folder. Download them once per
cluster:

    uv run python -m ccg.models.funnybirds
"""

from collections.abc import Callable
from pathlib import Path
from typing import Literal

import hydra
import torch
from omegaconf import DictConfig
from torch import nn
from torchvision.models import resnet50, vgg16

from ccg.data.download import fetch
from ccg.models.architectures import (
    VisionTransformer,
    layered_resnet,
    layered_vgg,
    layered_vit,
)
from ccg.models.layered import LayeredModel


Architecture = Literal["resnet50", "vgg16", "vit_b_16"]
URL = "https://download.visinf.tu-darmstadt.de/data/funnybirds/models/"
FOLDER = "funnybirds"
NUM_CLASSES = 50
CHECKPOINTS: dict[Architecture, tuple[str, str]] = {
    "resnet50": (
        "resnet50_final_0_checkpoint_best.pth.tar",
        "ed06cc81f6fd7621b12eb8524fd5cfc2",
    ),
    "vgg16": (
        "vgg16_final_1_checkpoint_best.pth.tar",
        "84637d4c4c85762e62033a1b9e84ae92",
    ),
    "vit_b_16": (
        "vit_base_patch16_224_final_1_checkpoint_best.pth.tar",
        "c0e60f8ca0a88e39dcf8743f7cb87219",
    ),
}


def _resnet() -> tuple[nn.Module, LayeredModel]:
    model = resnet50(num_classes=NUM_CLASSES)
    return model, layered_resnet(model)


def _vgg() -> tuple[nn.Module, LayeredModel]:
    model = vgg16(num_classes=NUM_CLASSES)
    return model, layered_vgg(model)


def _vit() -> tuple[nn.Module, LayeredModel]:
    model = VisionTransformer(num_classes=NUM_CLASSES)
    return model, layered_vit(model)


BUILDERS: dict[Architecture, Callable[[], tuple[nn.Module, LayeredModel]]] = {
    "resnet50": _resnet,
    "vgg16": _vgg,
    "vit_b_16": _vit,
}


def download(root: Path, architecture: Architecture) -> Path:
    """Download a checkpoint into ``root`` unless it is there; return its path."""
    name, md5 = CHECKPOINTS[architecture]
    path = Path(root) / FOLDER / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f".tmp-{name}")  # never leave a broken checkpoint
        try:
            fetch(URL + name, md5, partial)
            partial.rename(path)
        finally:
            partial.unlink(missing_ok=True)
    return path


def build(architecture: Architecture) -> LayeredModel:
    """The architecture with random weights, split into layers."""
    return BUILDERS[architecture]()[1]


def load(root: Path, architecture: Architecture) -> LayeredModel:
    """The released model, split into layers, in eval mode (downloaded if missing)."""
    model, layered = BUILDERS[architecture]()
    checkpoint = torch.load(
        download(root, architecture), map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["state_dict"])
    return layered.eval()


@hydra.main(config_path="../../configs", config_name="base", version_base=None)
def main(config: DictConfig) -> None:
    for architecture in CHECKPOINTS:
        print(download(Path(config.models_path), architecture))


if __name__ == "__main__":
    main()
