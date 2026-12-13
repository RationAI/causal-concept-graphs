import pytest
import torch
from hydra import compose, initialize_config_dir

from ccg.data.targets import MISSING, Target
from ccg.experiments.funnybirds_probes import level_means
from ccg.probes import baseline_scores, fit_probes
from tests.test_setup import CONFIG_DIR


def _data(n: int, seed: int) -> tuple[torch.Tensor, dict[str, Target]]:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 6, generator=generator)
    category = x[:, :3].argmax(1)
    category[:5] = MISSING
    targets = {
        "binary": Target((x[:, 0] > 0).float(), "binary"),
        "categorical": Target(category, "categorical"),
        "regression": Target(3 * x[:, 4] - x[:, 5] + 10, "regression"),
        "noise": Target((torch.rand(n, generator=generator) > 0.5).float(), "binary"),
    }
    return x, targets


def test_fit_probes() -> None:
    (x, targets), (x_test, test_targets) = _data(2000, 0), _data(500, 1)
    scores = fit_probes(x, targets, x_test, test_targets, epochs=300)
    assert scores["binary"] > 0.97
    assert scores["categorical"] > 0.9
    assert scores["regression"] > 0.99
    assert scores["noise"] < 0.6


def test_baseline_scores() -> None:
    train = {"b": Target(torch.tensor([1.0, 1.0, 0.0]), "binary")}
    train["c"] = Target(torch.tensor([2, 2, MISSING]), "categorical")
    train["r"] = Target(torch.tensor([1.0, 2.0, 3.0]), "regression")
    test = {
        "b": Target(torch.tensor([1.0, 0.0]), "binary"),
        "c": Target(torch.tensor([2, 1]), "categorical"),
        "r": Target(torch.tensor([1.0, 3.0]), "regression"),
    }
    assert baseline_scores(train, test) == {"b": 0.5, "c": 0.5, "r": 0.0}


def test_level_means() -> None:
    scores = {"present/beak": 1.0, "present/eye": 0.5, "class": 0.9, "shape/tail": 0.2}
    assert level_means(scores) == {"present": 0.75, "shape": 0.2}


@pytest.mark.parametrize("model", ["resnet50", "vit_b_16"])
def test_experiment_config_composes(model: str) -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(
            config_name="base",
            overrides=["+experiment=funnybirds_probes", f"model=funnybirds_{model}"],
        )
    assert config.layers is None
    assert config.metadata.run_name == f"funnybirds-probes-{model}"
