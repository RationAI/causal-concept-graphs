# Python Template

A quickstart template for RationAI Python projects using Hydra, MLflow, and uv.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repository-url>
    cd <your-repository>
    ```
2.  **Install uv:**
    Follow the instructions on the [uv website](https://docs.astral.sh/uv/getting-started/installation/) if you don't have it installed.
3.  **Install dependencies:**
    This command creates a virtual environment and installs all necessary packages defined in [`pyproject.toml`](pyproject.toml).
    ```bash
    uv sync
    ```
    or if you need to submit a job to a cluster, use:
    ```bash
    uv sync --extra job
    ```

## Getting Started

After creating a repository from this template:

1.  Rename the `project_name/` package and update `name` in [`pyproject.toml`](pyproject.toml).
2.  Fill in the `TODO` values in [`configs/base.yaml`](configs/base.yaml) (data path, project path, MLflow experiment name).
3.  Replace `project_name` in [`scripts/run_job.py`](scripts/run_job.py).

## Configuration

This project uses [Hydra](https://hydra.cc/) for configuration management.

-   Configuration files are located in the [`configs/`](configs) directory.
-   [`configs/base.yaml`](configs/base.yaml) is the default project configuration which all other configurations inherit from.
-   You can override configuration parameters directly from the command line:
    ```bash
    uv run python -m <project_name> metadata.run_name=my-run
    ```
    This is recommended during development. When submitting final changes to the main branch, create separate experiment configuration files in an `experiment` subdirectory for better organization and reproducibility.
-   Please do not delete the `configs/hydra` directory as it is required for Hydra execution.
-   Organize the configs directory as shown below. Only `hydra/` and `base.yaml` come with the template; add the other folders as your project needs them.
    ```plaintext
    configs
    ├── experiment                  # Experiment-specific configurations
    │   └── <some_experiment>.yaml
    ├── hydra                       # Hydra settings (do not delete)
    │   ├── default.yaml
    │   └── job_logging
    │       └── custom.yaml
    └── base.yaml                   # Default configuration inherited by all others
    ```

## Experiment Tracking

Runs are logged to [MLflow](https://mlflow.org/). The experiment and run are set by the `metadata` section of the config, and the resolved config is logged as an artifact of every run.

-   On the cluster, set `MLFLOW_TRACKING_URI` to the tracking server.
-   Locally, runs are stored in `mlflow.db`. Browse them with:
    ```bash
    uv run mlflow ui
    ```

## Usage

```bash
uv run python -m <project_name>
```

To run on the cluster, edit and run [`scripts/run_job.py`](scripts/run_job.py):

```bash
uv run python scripts/run_job.py
```

## Testing, Linting, Formatting and Type Checking

```bash
uv run pytest    # Run tests
uvx ruff check   # Check and fix linting issues
uvx ruff format  # Format code
uv run mypy .    # Run mypy
```