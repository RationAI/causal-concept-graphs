"""Template for a cluster job. Do not fill it in here.

Copy it to the gitignored `jobs/` folder (same subfolders as `scripts/`), replace every
`...`, and submit with the project environment:

    uv run python jobs/<path>.py

The job runs on either cluster: `PUBLIC = True` submits to the public cluster
(kuba-cluster), `False` to the sensitive one (kubas-cluster). On both it logs to the
public MLflow, read from `.env.public` at submit time, and caches large artifacts in
`/mnt/projects/causal_concept_graphs`, a different folder on each cluster.
"""

import shlex
from pathlib import Path

from kube_jobs import storage, submit_job


PUBLIC = ...  # True: public cluster, False: sensitive cluster
JOB_NAME = "ccg-..."  # at most 63 characters, with the username suffix
BRANCH = ...
COMMAND = "uv run python -m ccg.experiments.... +experiment=..."
ENV_FILE = ".env.public"


def mlflow_exports(env_file: str) -> list[str]:
    """Shell exports for every variable in the repository's env file."""
    path = next(
        parent / env_file
        for parent in Path(__file__).resolve().parents
        if (parent / env_file).exists()
    )
    exports = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, value = line.split("=", 1)
            exports.append(f"export {key}={shlex.quote(value)}")
    return exports


submit_job(
    job_name=JOB_NAME,
    username=...,
    public=PUBLIC,
    image="cerit.io/rationai/base:2.0.6",
    cpu=...,
    memory=...,
    script=[
        *mlflow_exports(ENV_FILE),
        "git clone https://github.com/RationAI/causal-concept-graphs.git workdir",
        "cd workdir",
        f"git checkout {BRANCH}",
        "uv sync --frozen",
        COMMAND,
    ],
    storage=[storage.public.PROJECTS if PUBLIC else storage.secure.PROJECTS],
)
