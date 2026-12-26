# Causal Concept Graphs

Adam Kukučka's PhD project (FI MU, RationAI group). The repo holds the code for the
experiments; the plan and the theory live on Overleaf.

## Goal

Explain pretrained vision models by concepts that are verified as causal variables, then
organise them into a causal graph across layers. A model is split as `f = g ∘ h`; concepts
come from a concept autoencoder `A = (E, D)` fitted on activations of one or several layers;
they are intervened on and checked against requirements R1–R4 of the RQ1 notes. The first
testbed is FunnyBirds (synthetic birds with known parts, part-removal interventions and part
masks), then CUB-200-2011 (known attributes).

## Reference texts (`overleaf/`, gitignored clones, read-only unless asked)

- `overleaf/6aaac64347dc3902a05ca859/` — Brno Ph.D. Talent 2026 application.
  `sections/02_project.tex` is the research plan: RQ1–RQ4, objectives O1–O5, schedule and
  milestones.
- `overleaf/6ad0d2e1c1baf308240c3056/main.tex` — working notes "RQ1: When Is a Concept a
  Causal Variable?": setting, the intervention map ι, requirements R1–R4, results, layers,
  crosscoders, open questions. Its notation is the notation of the code. Table "methods"
  states R1 per extraction method (PCA, NMF, SAE, ...).
- `overleaf/6ad0d2e1c1baf308240c3056/seminar/` — seminar log with its own `CLAUDE.md`;
  follow it when working there.

The clones may lag behind Overleaf; pulling needs the user's Overleaf token, which is never
stored. Never commit or push to them unless asked.

## Code structure

```plaintext
ccg/
├── models/          # layered.py: LayeredModel (named layers, h, g, h_between, latents)
│                    # architectures.py: ResNet-50, VGG16, own ViT-B/16 as LayeredModel
│                    # funnybirds.py: download/load of the released FunnyBirds checkpoints
├── data/            # cub.py, funnybirds.py (concept_targets, part_masks, interventions),
│                    # targets.py (Target, MISSING), splits.py
├── activations/     # pooled.py (one vector per image), spatial.py (per position)
├── concepts/
│   ├── methods/     # base.py (ConceptAutoencoder, checkpoint/restore), pca.py, nmf.py, sae.py
│   └── evaluation.py  # reconstruction, f_A fidelity, label AUC, localisation, dead concepts
├── probes.py        # linear probes for known concepts
├── artifacts.py     # log_large_artifact / load_large_artifact (MLflow + mount cache)
├── experiments/     # Hydra entry points: funnybirds_part_effects, funnybirds_probes,
│                    # funnybirds_concepts
└── interventions/ criteria/ graph/ refine/ naming/   # placeholders, empty so far
configs/             # base.yaml, model/, data/, experiment/, hydra/ (do not delete)
notebooks/           # exploration and analyses; committed without outputs
scripts/run_job.py   # cluster job template with `...` placeholders
tests/               # pytest; conftest.py caps torch at 4 threads
```

## How to run

- Environment: `uv sync --extra job` (a plain `uv sync` removes kube_jobs). Default groups
  are dev and notebooks.
- Checks: `uv run pytest`, `uvx ruff check`, `uvx ruff format`, `uv run mypy .` (the suite
  runs in about a minute).
- Experiments: `uv run python -m ccg.experiments.<name> +experiment=<name>`, models via
  `model=funnybirds_resnet50|funnybirds_vgg16|funnybirds_vit_b_16`, several with `-m`.
  Corpus-scale runs are cluster jobs (below); locally only light checks.
- A local smoke run must not log to the shared MLflow: set
  `MLFLOW_TRACKING_URI=sqlite:///<scratch>/mlflow.db` (the plain file store is refused by
  this MLflow version) and override `project_path`, keeping `data_path` and `models_path`
  pointed at the project folder. Use `workers=0` in the notebook pod (tiny /dev/shm).
- Notebooks: write them as py:percent, convert with
  `uvx --from jupytext --with jupyter_client jupytext --to ipynb --set-kernel ccg <file>.py`,
  execute with `jupyter nbconvert --to notebook --execute --output-dir notebooks/out`.
  The `ccg` kernel is registered once with
  `uv run python -m ipykernel install --user --name ccg --display-name "ccg (uv)"`.

## Conventions

- Notation follows the notes: `f = g ∘ h`, concept autoencoder `A = (E, D)`,
  `C = E ∘ h`, `γ = g ∘ D`, `f_A = γ ∘ C`, residual `ε(z) = z − D(E(z))`, layers `z_l`,
  `h_l`, `h_{l→l'}`. Name code after these objects.
- Pretrained models only. Nothing in this repo trains the explained models; only concept
  extraction methods (SAE, NMF, crosscoders, ...) are fitted.
- Concepts are extracted from several layers, on spatial positions, not pooled images.
  Which layers, how many concepts per layer and whether to keep all or only the best are
  open questions: keep them as config parameters, never hardcode one layer or one size.
- Plain PyTorch, no Lightning. Hydra for configuration, MLflow for tracking, uv for the
  environment.
- Experiments are `ccg/experiments/<name>.py` with configs in `configs/experiment/`.
- Docstrings avoid ambiguous Unicode that ruff flags (minus sign, en dash, ×); use `-`, `x`.
- Commits: one-line conventional messages (`feat(concepts): ...`), no body, no
  Co-Authored-By or other attribution; small logical commits on a feature branch; run
  `git reset` before splitting changes into commits. Commit and push only when asked.
- Feature branches open draft PRs into `develop` (`gh pr create --draft --base develop`),
  which the user reviews and asks to merge with a merge commit. `master` is merged only at
  the end of the project; never target it.

## Clusters, storage and MLflow

- Development happens in a notebook on the sensitive cluster (kubas-cluster), which sees
  the most. Jobs run on both clusters: `PUBLIC = True` is kuba-cluster (public, often
  full), `False` is kubas-cluster (sensitive).
- Until sensitive data is involved, everything logs to the **public MLflow**, on both
  clusters, experiment "Causal Concept Graphs". Its URL and credentials are in
  `.env.public`; `.env.sensitive` has the sensitive one. Both are gitignored; never print
  or commit their values.
- The notebook's own environment points at the sensitive MLflow, and `uv run --env-file`
  does not override it. Load the public one with `set -a; . ./.env.public; set +a` before
  running anything that talks to MLflow.
- The project folder is `/mnt/projects/causal_concept_graphs` on both clusters, but it is
  a different folder on each. MLflow is the source of truth; the mount only caches large
  artifacts (activations, dictionaries) under `artifacts/<run_id>/`, via
  `ccg.artifacts.log_large_artifact` / `load_large_artifact`. Small artifacts go to MLflow
  only. Datasets live in `<project>/data`, released checkpoints in `<project>/models`.
- `scripts/` holds job templates with `...` placeholders; never fill them in there. Filled
  copies go to the gitignored `jobs/` and are submitted with
  `uv run --extra job python jobs/<name>.py`. Templates export the public MLflow variables
  from `.env.public` at submit time.
- **Jobs check out `develop` only** (`BRANCH = "develop"`), never a feature branch: code a
  job needs goes through a PR and the merge first.
- Submitting is the user's call: show the job and wait. Watch it with
  `kubectl --context kubas-cluster-jobs`; job names get the cluster username appended.
  A finished job of the same name must be deleted before resubmitting.
