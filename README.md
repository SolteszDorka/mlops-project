# MLOps project

Tabular-data MLOps system: preprocessing, MLflow tracking and model registry,
FastAPI `/train` and `/predict`, request logging, Evidently drift dashboard, CI.

## Quick start

```
cp .env.example .env
make test
make lint
```

More sections (architecture, Docker, API usage, screenshots, AI usage, known issues) follow in later PRs.

## Data (DVC)

The raw dataset (Titanic, target `Survived`) is tracked by DVC; git only holds `data/raw/dataset.csv.dvc`.
The remote is a local folder next to the repo (`../dvc-storage`).

```
dvc pull          # fetch the dataset from the remote
dvc repro         # run preprocess -> train
dvc push          # upload new data
```

The paths and the target column come from `config.yaml` (`data.raw_path`, `data.target`).

## Running with Docker

```
cp .env.example .env
docker compose up --build
```

Start-up order: `mlflow` (5000) -> `bootstrap` (one-shot: downloads the dataset if missing, preprocesses,
trains and registers the first model as champion, exits) -> `api` (8000).
When `/health` is green, `/predict` and `/train` are ready.

- MLflow UI: http://localhost:5000
- API docs (Swagger): http://localhost:8000/docs

```
curl localhost:8000/health
curl -X POST localhost:8000/train -H 'content-type: application/json' -d '{"params": {"n_estimators": 200}}'
```

`/train` registers a new version every time, but only moves the `champion` alias when the new holdout metric is
at least as good as the current champion's (`promoted: false` otherwise).

## Pre-commit hooks

```
pip install -r requirements-dev.txt
pre-commit install          # runs on every commit
pre-commit run --all-files  # run manually
```

Hooks: end-of-file / whitespace / yaml checks, flake8, pyright, a fast pytest subset (config + preprocessing,
no MLflow) and gitleaks, which blocks commits that contain tokens. The real `.env` is git-ignored.

## Dashboard (Streamlit + Evidently)

`docker compose up` also starts the dashboard at http://localhost:8501. It shows the number of logged predict and
train requests, the distribution of predictions, and a **Report generálása** button that builds the Evidently
data drift report (training data vs. logged `/predict` inputs) and embeds the HTML.
With fewer than 30 logged predictions it shows a warning instead of a report.
The dashboard only calls `src/drift.py` and `src/request_log.py`; all logic lives in `src/`.
