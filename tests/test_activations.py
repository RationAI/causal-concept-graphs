import pytest
import torch
from torch import nn

from ccg.activations.pooled import Pooling, pool, pooled_latents
from ccg.models.layered import LayeredModel


def _pool(z: torch.Tensor, pooling: Pooling) -> torch.Tensor:
    pooled = pool(z, pooling)
    assert pooled is not None
    return pooled


def test_pool() -> None:
    maps = torch.arange(2 * 3 * 4, dtype=torch.float).reshape(2, 3, 2, 2)
    assert torch.equal(_pool(maps, "mean"), maps.mean(dim=(2, 3)))
    assert pool(maps, "cls") is None
    tokens = torch.randn(2, 5, 3)
    assert torch.equal(_pool(tokens, "cls"), tokens[:, 0])
    assert torch.allclose(_pool(tokens, "mean"), tokens[:, 1:].mean(1))
    vectors = torch.randn(2, 3)
    assert pool(vectors, "mean") is vectors
    assert pool(vectors, "cls") is None
    with pytest.raises(ValueError, match="cannot pool"):
        pool(torch.randn(2), "mean")


def test_pooled_latents() -> None:
    conv = nn.Conv2d(3, 4, 3, padding=1)
    model = LayeredModel(
        [
            ("conv", conv),
            ("flat", nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())),
        ],
        nn.Linear(4, 2),
    )
    images = [torch.randn(2, 3, 8, 8), torch.randn(3, 3, 8, 8)]
    features = pooled_latents(model, images, ["conv", "flat"], ["mean", "cls"])
    assert list(features) == ["conv/mean", "flat/mean"]
    assert features["conv/mean"].shape == (5, 4)
    assert features["conv/mean"].dtype == torch.float16
    expected = conv(images[1]).mean(dim=(2, 3)).half()
    assert torch.allclose(features["conv/mean"][2:], expected.detach(), atol=1e-3)
    assert torch.allclose(features["conv/mean"], features["flat/mean"], atol=1e-3)
