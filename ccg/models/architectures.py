"""Standard architectures split into named layers.

Each function takes a model with the parameter names of its usual implementation (so
released state dicts load into it) and returns a ``LayeredModel`` sharing its
parameters. The layers are the blocks where residual streams or feature maps are
usually read: residual blocks for ResNets, conv layers for VGG, transformer blocks for
ViTs.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import VGG, ResNet

from ccg.models.layered import LayeredModel


def layered_resnet(model: ResNet) -> LayeredModel:
    """Layers ``stem``, ``layer1.0``, ..., ``layer4.2`` (one per residual block).

    ``z_l`` is a feature map ``(batch, channels, height, width)``.
    """
    layers: list[tuple[str, nn.Module]] = [
        ("stem", nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool))
    ]
    for stage in ("layer1", "layer2", "layer3", "layer4"):
        blocks: nn.Sequential = getattr(model, stage)
        layers += [(f"{stage}.{i}", block) for i, block in enumerate(blocks)]
    output = nn.Sequential(model.avgpool, nn.Flatten(1), model.fc)
    return LayeredModel(layers, output)


def layered_vgg(model: VGG) -> LayeredModel:
    """Layers ``conv1_1``, ..., ``conv5_3`` (conv + ReLU), ``fc6`` and ``fc7``.

    The max pool closing a block belongs to the block's last conv layer, so e.g.
    ``conv1_2`` is already pooled. ``fc6`` includes the average pool and flattening.
    Conv latents are feature maps, ``fc6`` and ``fc7`` vectors.
    """
    convs: list[tuple[str, list[nn.Module]]] = []
    block, conv = 1, 0
    for module in model.features:
        if isinstance(module, nn.Conv2d):
            conv += 1
            convs.append((f"conv{block}_{conv}", [module]))
        else:  # ReLU, or the max pool closing the block
            convs[-1][1].append(module)
            if isinstance(module, nn.MaxPool2d):
                block, conv = block + 1, 0
    layers: list[tuple[str, nn.Module]] = [
        (name, nn.Sequential(*modules)) for name, modules in convs
    ]
    head = list(model.classifier)
    layers.append(("fc6", nn.Sequential(model.avgpool, nn.Flatten(1), *head[:3])))
    layers.append(("fc7", nn.Sequential(*head[3:6])))
    return LayeredModel(layers, head[6])


class PatchEmbedding(nn.Module):
    def __init__(self, embed_dim: int, patch_size: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, dim // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(batch, tokens, dim))


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim, mlp_ratio * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class VisionTransformer(nn.Module):
    """ViT with the parameter names of timm's original ``VisionTransformer``.

    Inputs of another size are resized (nearest) to ``image_size``, as the FunnyBirds
    models expect.
    """

    def __init__(
        self,
        num_classes: int,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        heads: int = 12,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_embed = PatchEmbedding(embed_dim, patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        patches = (image_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, patches + 1, embed_dim))
        self.blocks = nn.ModuleList(
            Block(embed_dim, heads, mlp_ratio) for _ in range(depth)
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Linear(embed_dim, num_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(x, (self.image_size, self.image_size))
        tokens = self.patch_embed(x)
        cls = self.cls_token.expand(len(tokens), -1, -1)
        return torch.cat([cls, tokens], dim=1) + self.pos_embed

    def classify(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(tokens)[:, 0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(x)
        for block in self.blocks:
            tokens = block(tokens)
        return self.classify(tokens)


class _Call(nn.Module):
    """A method of a module as a layer (the module's parameters stay registered)."""

    def __init__(self, module: VisionTransformer, method: str) -> None:
        super().__init__()
        self.module = module
        self.method = method

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return getattr(self.module, self.method)(x)


def layered_vit(model: VisionTransformer) -> LayeredModel:
    """Layers ``embed`` (tokens + positions) and ``block0``, ..., ``block11``.

    ``z_l`` is the residual stream ``(batch, 1 + patches, dim)``, class token first.
    """
    layers: list[tuple[str, nn.Module]] = [("embed", _Call(model, "embed"))]
    layers += [(f"block{i}", block) for i, block in enumerate(model.blocks)]
    return LayeredModel(layers, _Call(model, "classify"))
