"""Large artifacts: logged to MLflow and cached on the project mount.

MLflow is the source of truth for every artifact. Large ones (activations, fitted
dictionaries, ...) are also kept on the project mount so that repeated runs do not
download them again. The cache is keyed by the MLflow run id,

    <project_path>/artifacts/<run_id>/<artifact_path>

so a copy on the mount is always the artifact of exactly that run and can never go stale.
The mount is a different folder on each cluster; whatever is missing there is downloaded
from MLflow and cached. Small artifacts (tables, configs, metrics) are not cached: log and
load them with MLflow directly.
"""

import os
import shutil
import tempfile
from pathlib import Path

import mlflow


CACHE_DIR = "artifacts"


def cache_path(project_path: str | Path, run_id: str, artifact_path: str) -> Path:
    """Location of a run's artifact in the mount cache."""
    return Path(project_path) / CACHE_DIR / run_id / artifact_path


def _writable(path: Path) -> bool:
    """Whether files can be created under `path` (its nearest existing ancestor)."""
    while not path.exists():
        path = path.parent
    return os.access(path, os.W_OK)


def log_large_artifact(
    local_path: str | Path, project_path: str | Path, artifact_path: str | None = None
) -> Path | None:
    """Log a file or directory to the active MLflow run and cache it on the mount.

    Args:
        local_path: File or directory to log.
        project_path: Project folder on the mount.
        artifact_path: Directory within the run's artifacts to log into, as in
            `mlflow.log_artifact`; the cached copy keeps the same layout.

    Returns:
        The cached copy, or None if the mount is not writable (the artifact is then
        only in MLflow).
    """
    run = mlflow.active_run()
    if run is None:
        raise RuntimeError("log_large_artifact needs an active MLflow run.")
    local_path = Path(local_path)
    if local_path.is_dir():
        mlflow.log_artifacts(str(local_path), artifact_path)
    else:
        mlflow.log_artifact(str(local_path), artifact_path)

    relative = str(Path(artifact_path or "") / local_path.name)
    target = cache_path(project_path, run.info.run_id, relative)
    if target.resolve() == local_path.resolve():
        return target
    if not _writable(target.parent):
        return None
    _copy_atomically(local_path, target)
    return target


def load_large_artifact(
    run_id: str, artifact_path: str, project_path: str | Path
) -> Path:
    """Return a local path to a run's artifact, from the mount cache or from MLflow.

    On a cache miss the artifact is downloaded and, if the mount is writable, stored
    in the cache for the next run; otherwise it goes to a temporary directory.
    """
    target = cache_path(project_path, run_id, artifact_path)
    if target.exists():
        return target
    if not _writable(target.parent):
        download_dir = tempfile.mkdtemp(prefix="ccg-artifact-")
        return Path(
            mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path=artifact_path, dst_path=download_dir
            )
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".tmp-") as tmp:
        downloaded = Path(
            mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path=artifact_path, dst_path=tmp
            )
        )
        _replace(downloaded, target)
    return target


def _copy_atomically(source: Path, target: Path) -> None:
    """Copy `source` to `target` via a temporary sibling, so readers never see a part."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".tmp-") as tmp:
        staged = Path(tmp) / source.name
        if source.is_dir():
            shutil.copytree(source, staged)
        else:
            shutil.copy2(source, staged)
        _replace(staged, target)


def _replace(staged: Path, target: Path) -> None:
    """Move a staged file or directory into place; keep an existing complete copy."""
    if target.exists():
        return
    staged.rename(target)
