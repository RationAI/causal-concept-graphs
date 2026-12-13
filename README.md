# Causal Concept Graphs

Explaining deep vision models through interventionally verified concept structure.

A trained model is split as `f = g ∘ h`. Concepts are extracted from its activations with a
concept autoencoder `A = (E, D)`, intervened on, checked as causal variables (requirements
R1–R4), and organised into a causal graph over the layers of the network. The repository
only explains pretrained models; the only components trained here are concept extraction
methods such as sparse autoencoders.

## Layout

```plaintext
ccg/
├── models/          # pretrained models as f = g ∘ h with named layers
├── data/            # datasets with known concepts (CUB-200-2011 first)
├── activations/     # extraction and caching of layer activations
├── concepts/        # concept autoencoders A = (E, D)
│   └── methods/     # NMF, SAE, crosscoder, ...
├── interventions/   # residual-preserving and interchange interventions
├── criteria/        # R1 consistency, R2 interventional fidelity, R3 realism, R4
├── graph/           # concept graph and SCM: discovery, fidelity, completeness
├── refine/          # causal diagnostics feeding back into extraction (later)
├── naming/          # graph-informed concept naming (later)
└── experiments/     # Hydra entry points
configs/
├── model/ data/ method/ experiment/
├── hydra/           # Hydra settings (do not delete)
└── base.yaml        # inherited by every configuration
notebooks/           # dataset exploration and experiment analyses
scripts/             # cluster job launchers
tests/
```

## Installation

```bash
uv sync
```

To submit jobs to the cluster, add the `job` extra: `uv sync --extra job`.

## Usage

Experiments are Hydra entry points:

```bash
uv run python -m ccg.experiments.<name> +experiment=<config>
```

Parameters can be overridden from the command line during development; finished
experiments get their own file in `configs/experiment/`.

## Data

[CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) lives in
`data_path` of the project folder, once per cluster. Download it there (1.1 GB, checked
against its MD5) with

```bash
uv run python -m ccg.data.cub
```

Its 312 attributes are the known concepts: per image as annotated (`concepts=raw`) or the
112 class-level attributes of Concept Bottleneck Models (`concepts=cbm`). Validation is a
seeded 20 % of the official train split. Each image also has the certainty of every
annotation, 15 part keypoints and the bird's bounding box.

[FunnyBirds](https://github.com/visinf/funnybirds) (1.5 GB) is synthetic: birds rendered from
five parts (beak, eye, foot, tail, wing) whose 26 variants are the concepts, with part maps,
render parameters and, for the test set, rendered part and background interventions.

```bash
uv run python -m ccg.data.funnybirds
```

## Models

Explained models are pretrained and never trained here. `ccg.models` splits them into named
layers, `z_l = g_l(z_{l-1})`, as a `LayeredModel` with `h(x, l)`, `h_between(z, l, l')`,
`g(z, l)` and `latents(x, layers)` (several `z_l` in one pass), so concepts can be read
from any set of layers. The FunnyBirds models (ResNet-50, VGG16, ViT-B/16) released by its
authors live in `models_path` of the project folder; download them once per cluster with

```bash
uv run python -m ccg.models.funnybirds
```

## Notebooks

`notebooks/` explores the datasets (`explore_cub.ipynb`, `explore_funnybirds.ipynb`) and
analyses experiment results from MLflow (`funnybirds_part_effects.ipynb`,
`funnybirds_probes.ipynb`). They read the data from the project folder and run on the `ccg` kernel, the project
environment, registered once with

```bash
uv run python -m ipykernel install --user --name ccg --display-name "ccg (uv)"
```

Commit them without outputs, which show dataset images; executed copies go to the
gitignored `notebooks/out/`.

## MLflow, storage and cluster jobs

Runs are logged to the public RationAI [MLflow](https://mlflow.org/). Put its URL and
credentials in a `.env.public` file (gitignored) and load it before running:

```bash
set -a; . ./.env.public; set +a
```

Large artifacts are also cached in the project folder `/mnt/projects/causal_concept_graphs`
under `artifacts/<run_id>/` (see [`ccg/artifacts.py`](ccg/artifacts.py)); anything missing
there is downloaded from MLflow.

Jobs run on the public or the sensitive cluster. [`scripts/`](scripts) holds templates: copy
one to the gitignored `jobs/` folder, fill in the `...` values, and submit it with
`uv run python jobs/<path>.py` (needs `uv sync --extra job`).

## Testing, Linting, Formatting and Type Checking

```bash
uv run pytest
uvx ruff check
uvx ruff format
uv run mypy .
```
