# Causal Concept Graphs

Adam Kukučka's PhD project (FI MU, RationAI group). The repo holds the code for the
experiments; the plan and the theory live on Overleaf.

## Reference texts (`overleaf/`, gitignored clones, read-only unless asked)

- `overleaf/6aaac64347dc3902a05ca859/` — Brno Ph.D. Talent 2026 application.
  `sections/02_project.tex` is the research plan: RQ1–RQ4, objectives O1–O5, schedule and
  milestones.
- `overleaf/6ad0d2e1c1baf308240c3056/main.tex` — working notes "RQ1: When Is a Concept a
  Causal Variable?": setting, the intervention map ι, requirements R1–R4, results, layers,
  crosscoders, open questions. Its notation is the notation of the code.
- `overleaf/6ad0d2e1c1baf308240c3056/seminar/` — seminar log with its own `CLAUDE.md`;
  follow it when working there.

The clones may lag behind Overleaf; pulling needs the user's Overleaf token. Never commit or
push to them unless asked.

## Conventions

- Notation follows the notes: `f = g ∘ h`, concept autoencoder `A = (E, D)`,
  `C = E ∘ h`, `γ = g ∘ D`, `f_A = γ ∘ C`, residual `ε(z) = z − D(E(z))`, layers `z_l`,
  `h_l`, `h_{l→l'}`. Name code after these objects.
- Pretrained models only. Nothing in this repo trains the explained models; only concept
  extraction methods (SAE, NMF, crosscoders, ...) are fitted.
- Plain PyTorch, no Lightning. Hydra for configuration, MLflow for tracking, uv for the
  environment.
- First target: pretrained models fine-tuned on CUB-200-2011, whose attribute annotations
  give known concepts.
- Experiments are `ccg/experiments/<name>.py` with configs in `configs/experiment/`.
- Corpus-scale extraction, fitting and evaluation run as cluster jobs; locally run only
  light checks and small synthetic tests.
- Check with `uv run pytest`, `uvx ruff check`, `uvx ruff format` and `uv run mypy .`.
  In this notebook sync with `uv sync --extra job` (a plain `uv sync` removes kube_jobs).
- Feature branches open draft PRs into `develop`, which the user reviews. `master` is
  merged only at the end of the project; never target it.

## Clusters, storage and MLflow

- Development happens in this notebook on the sensitive cluster (kubas-cluster), which sees
  the most. Jobs run on both clusters: `PUBLIC = True` is kuba-cluster (public, often
  full), `False` is kubas-cluster (sensitive).
- Until sensitive data is involved, everything logs to the **public MLflow**, on both
  clusters. Its URL and credentials are in `.env.public`; `.env.sensitive` has the
  sensitive one. Both are gitignored; never print or commit their values.
- The notebook's own environment points at the sensitive MLflow, and `uv run --env-file`
  does not override it. Load the public one with
  `set -a; . ./.env.public; set +a` before running anything that talks to MLflow.
- The project folder is `/mnt/projects/causal_concept_graphs` on both clusters, but it is
  a different folder on each. MLflow is the source of truth; the mount only caches large
  artifacts (activations, dictionaries) under `artifacts/<run_id>/`, via
  `ccg.artifacts.log_large_artifact` / `load_large_artifact`. A miss downloads from MLflow
  and fills the cache. Small artifacts go to MLflow only.
- Datasets (CUB) live in the project folder, not in `/mnt/data` (pathology data).
- `scripts/` holds job templates with `...` placeholders; never fill them in there. Filled
  copies go to the gitignored `jobs/` (same subfolders) and are submitted with
  `uv run python jobs/<path>.py`. Templates export the public MLflow variables from
  `.env.public` at submit time. Submitting is the user's call: show the job and wait.
