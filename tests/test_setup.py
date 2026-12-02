import importlib
import pkgutil
from pathlib import Path

from hydra import compose, initialize_config_dir

import ccg


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_all_subpackages_import() -> None:
    names = [m.name for m in pkgutil.walk_packages(ccg.__path__, prefix="ccg.")]
    for name in names:
        if name != "ccg.__main__":
            importlib.import_module(name)
    assert "ccg.concepts.methods" in names


def test_base_config_composes() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(config_name="base")
    assert config.metadata.experiment_name == "Causal Concept Graphs"
