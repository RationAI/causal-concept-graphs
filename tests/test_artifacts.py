import os
from collections.abc import Iterator
from pathlib import Path

import mlflow
import pytest

from ccg.artifacts import cache_path, load_large_artifact, log_large_artifact


@pytest.fixture
def local_mlflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    experiment_id = mlflow.create_experiment(
        "test", artifact_location=(tmp_path / "mlruns").as_uri()
    )
    mlflow.set_experiment(experiment_id=experiment_id)
    yield


def _logged_run(tmp_path: Path, project: Path) -> tuple[str, Path | None]:
    source = tmp_path / "acts.npy"
    source.write_bytes(b"activations")
    with mlflow.start_run() as run:
        cached = log_large_artifact(source, project, artifact_path="activations")
    return run.info.run_id, cached


def test_log_caches_under_run_id(local_mlflow: None, tmp_path: Path) -> None:
    project = tmp_path / "project"
    run_id, cached = _logged_run(tmp_path, project)
    assert cached == cache_path(project, run_id, "activations/acts.npy")
    assert cached.read_bytes() == b"activations"
    assert not list(cached.parent.glob(".tmp-*"))


def test_load_hits_cache(local_mlflow: None, tmp_path: Path) -> None:
    project = tmp_path / "project"
    run_id, cached = _logged_run(tmp_path, project)
    assert load_large_artifact(run_id, "activations/acts.npy", project) == cached


def test_load_miss_downloads_into_cache(local_mlflow: None, tmp_path: Path) -> None:
    run_id, _ = _logged_run(tmp_path, tmp_path / "cluster_a")
    other = tmp_path / "cluster_b"
    path = load_large_artifact(run_id, "activations/acts.npy", other)
    assert path == cache_path(other, run_id, "activations/acts.npy")
    assert path.read_bytes() == b"activations"


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permissions")
def test_read_only_mount_falls_back_to_mlflow(
    local_mlflow: None, tmp_path: Path
) -> None:
    run_id, _ = _logged_run(tmp_path, tmp_path / "cluster_a")
    read_only = tmp_path / "read_only"
    read_only.mkdir()
    read_only.chmod(0o555)
    try:
        path = load_large_artifact(run_id, "activations/acts.npy", read_only)
        assert path.read_bytes() == b"activations"
        assert not path.is_relative_to(read_only)
    finally:
        read_only.chmod(0o755)
