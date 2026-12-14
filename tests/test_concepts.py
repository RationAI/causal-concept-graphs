import itertools

import pytest
import torch
from hydra import compose, initialize_config_dir
from torch import nn

from ccg.activations.spatial import (
    from_positions,
    full_latents,
    grid,
    sampled_positions,
    to_positions,
)
from ccg.concepts.evaluation import (
    Labels,
    auc,
    average_ranks,
    binary_labels,
    evaluate,
    label_auc,
)
from ccg.concepts.methods.base import ConceptAutoencoder, restore
from ccg.concepts.methods.nmf import NMF
from ccg.concepts.methods.pca import PCA
from ccg.concepts.methods.sae import TopKSAE
from ccg.data.targets import MISSING, Target
from ccg.models.layered import LayeredModel
from tests.test_setup import CONFIG_DIR


def _r2(autoencoder: ConceptAutoencoder, z: torch.Tensor) -> float:
    residual = (autoencoder(z) - z).pow(2).sum()
    return float(1 - residual / (z - z.mean(0)).pow(2).sum())


def _sparse_data(n: int = 2000, dim: int = 16, atoms: int = 6) -> torch.Tensor:
    """Non-negative data from a few non-negative atoms, two active per row."""
    generator = torch.Generator().manual_seed(0)
    basis = torch.rand(atoms, dim, generator=generator)
    codes = torch.zeros(n, atoms)
    active = torch.rand(n, atoms, generator=generator).argsort(1)[:, :2]
    codes.scatter_(1, active, torch.rand(n, 2, generator=generator) + 0.5)
    return codes @ basis


def test_pca() -> None:
    z = torch.randn(500, 3) @ torch.randn(3, 8) + 2.0
    pca = PCA(3).fit(z)
    assert _r2(pca, z) > 0.999
    v = torch.randn(10, 3)
    assert torch.allclose(pca.encode(pca.decode(v)), v, atol=1e-4)  # E ∘ D = id
    assert torch.allclose(pca.components @ pca.components.T, torch.eye(3), atol=1e-5)


def test_nmf() -> None:
    z = _sparse_data()
    nmf = NMF(6, iterations=500, encode_iterations=200).fit(z)
    assert _r2(nmf, z) > 0.95
    assert (nmf.encode(z) >= 0).all()
    assert torch.allclose(nmf.basis.norm(dim=1), torch.ones(6), atol=1e-4)
    with pytest.raises(ValueError, match="non-negative"):
        NMF(2).fit(torch.randn(10, 4))


def test_topk_sae() -> None:
    z = _sparse_data()
    sae = TopKSAE(12, k=2, epochs=60, batch_size=256, lr=1e-2).fit(z)
    v = sae.encode(z)
    assert ((v != 0).sum(1) <= 2).all()
    assert (v >= 0).all()
    assert _r2(sae, z) > 0.8
    assert TopKSAE(4, k=8).k == 4


@pytest.mark.parametrize(
    "autoencoder",
    [PCA(4), NMF(4, iterations=20), TopKSAE(4, k=2, epochs=2, batch_size=64)],
)
def test_checkpoint_round_trip(autoencoder: ConceptAutoencoder) -> None:
    z = _sparse_data(200)
    autoencoder.fit(z)
    restored = restore(autoencoder.checkpoint())
    assert type(restored) is type(autoencoder)
    assert torch.allclose(restored(z), autoencoder(z))


def test_positions_round_trip() -> None:
    maps = torch.randn(2, 3, 4, 5)
    positions = to_positions(maps)
    assert positions.shape == (2, 20, 3) and grid(maps) == (4, 5)
    assert torch.equal(positions[0, 6], maps[0, :, 1, 1])  # row-major
    assert torch.equal(from_positions(positions, maps), maps)
    tokens = torch.randn(2, 1 + 9, 3)
    assert grid(tokens) == (3, 3)
    assert torch.equal(to_positions(tokens), tokens[:, 1:])
    assert torch.equal(from_positions(to_positions(tokens), tokens), tokens)
    vectors = torch.randn(2, 3)
    assert grid(vectors) == (1, 1)
    assert torch.equal(from_positions(to_positions(vectors), vectors), vectors)
    with pytest.raises(ValueError, match="square"):
        grid(torch.randn(1, 1 + 8, 3))


def _conv_model() -> LayeredModel:
    torch.manual_seed(0)
    return LayeredModel(
        [
            ("conv", nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU())),
            ("pool", nn.Sequential(nn.AdaptiveAvgPool2d(2), nn.ReLU())),
        ],
        nn.Sequential(nn.Flatten(), nn.Linear(16, 3)),
    )


def test_sampled_and_full_latents() -> None:
    model = _conv_model()
    images = [torch.randn(2, 3, 8, 8), torch.randn(3, 3, 8, 8)]
    sampled = sampled_positions(model, images, ["conv", "pool"], per_image=5)
    assert sampled["conv"].shape == (25, 4)  # 5 of 64 positions per image
    assert sampled["pool"].shape == (20, 4)  # all 4 positions
    assert sampled["conv"].dtype == torch.float16
    full = full_latents(model, images, ["conv"])
    assert full["conv"].shape == (5, 4, 8, 8)
    first = to_positions(full["conv"][:2].float()).flatten(0, 1)
    rows = {tuple(r.tolist()) for r in first.half()}
    assert all(tuple(r.tolist()) in rows for r in sampled["conv"][:10])


def test_average_ranks_and_auc() -> None:
    x = torch.tensor([[1.0], [3.0], [3.0], [2.0]])
    assert average_ranks(x)[:, 0].tolist() == [1.0, 3.5, 3.5, 2.0]
    scores = torch.tensor([0.1, 0.4, 0.4, 0.8, 0.3])
    labels = torch.tensor([False, True, False, True, False])
    pairs = [
        1.0 if p > q else 0.5 if p == q else 0.0
        for (p, a), (q, b) in itertools.product(
            zip(scores, labels, strict=True), repeat=2
        )
        if a and not b
    ]
    result = auc(scores[:, None], labels[:, None])
    assert result.shape == (1, 1)
    assert float(result) == pytest.approx(sum(pairs) / len(pairs))
    assert auc(scores[:, None], torch.ones(5, 1, dtype=torch.bool)).isnan().all()


def test_binary_labels() -> None:
    targets = {
        "present/tail": Target(torch.tensor([1.0, 0.0, 1.0]), "binary"),
        "colour/tail": Target(torch.tensor([0, MISSING, 1]), "categorical"),
        "pitch": Target(torch.randn(3), "regression"),
    }
    labels = binary_labels(targets, {"colour/tail": ["red", "blue"]})
    assert labels.names == ["present/tail", "colour/tail=red", "colour/tail=blue"]
    assert labels.levels == ["present", "colour", "colour"]
    assert labels.values[:, 1].tolist() == [True, False, False]
    assert labels.valid[:, 1].tolist() == [True, False, True]
    scores = torch.tensor([[1.0], [0.0], [0.5]])
    aucs = label_auc(scores, labels)
    assert float(aucs[0, 0]) == 1.0
    assert float(aucs[0, 1]) == 1.0  # on the two rows with a tail


def test_evaluate_finds_a_planted_concept() -> None:
    """A part that is one channel of the latent, found by PCA and localised."""
    model = _conv_model()
    n = 40
    present = torch.arange(n) % 2 == 0
    latents = torch.rand(n, 4, 8, 8) * 0.1
    masks = torch.zeros(n, 1, 8, 8)
    masks[present, :, :4, :4] = 1.0
    latents[:, 0] += 5 * masks[:, 0]  # channel 0 lights up on the part
    labels = Labels(
        names=["present/part"],
        targets=["present/part"],
        values=present[:, None],
        valid=torch.ones(n, 1, dtype=torch.bool),
    )
    classes = model.g(latents, "conv").argmax(1)
    pca = PCA(4).fit(to_positions(latents).flatten(0, 1))
    result = evaluate(
        pca, model, "conv", latents, classes, labels, [0], masks, batch_size=8
    )
    assert result.metrics["reconstruction_r2"] > 0.999
    assert result.metrics["agreement"] == 1.0
    assert result.metrics["model_accuracy"] == 1.0
    assert result.metrics["label_auc/present"] == 1.0
    assert result.metrics["localisation/present"] > 0.9
    assert result.metrics["localisation_share/present"] == pytest.approx(0.25)
    assert result.labels[0]["concept"] == 0  # the first principal direction


def test_experiment_config_composes() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose("base", overrides=["+experiment=funnybirds_concepts"])
    assert config.model.architecture == "resnet50"
    assert set(config.methods) == {"pca", "nmf", "sae"}
    assert config.methods.sae.seed == config.seed
