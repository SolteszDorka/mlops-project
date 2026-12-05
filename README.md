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
