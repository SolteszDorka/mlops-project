# MLOps féléves projekt

Egyetlen `docker compose up` paranccsal induló MLOps rendszer táblázatos adatra: előfeldolgozás (DVC), tanítás és
model registry MLflow-val, FastAPI REST API (`/train`, `/predict`), kérés- és predikciólogolás SQLite-ba,
Evidently drift report Streamlit dashboardon, GitHub Actions CI.
A modell jósága nem számít: a rendszer **automatikusan megakadályozza a romlást**, az új modell csak akkor kerül
élesbe (champion alias), ha legalább olyan jó, mint a jelenlegi.

## Dataset és célváltozó

Titanic (891 sor), bináris osztályozás, célváltozó: `Survived`. Hiányzó értékek (`Age`, `Cabin`, `Embarked`) és
kategorikus oszlopok (`Sex`, `Embarked`) is vannak benne, így az előfeldolgozás értelmes.
Az elérési út és a célváltozó a `config.yaml`-ból jön (`data.raw_path`, `data.target`), a kód bármely táblázatos
osztályozási datasettel működik. A nyers CSV-t DVC követi, a gitben csak a `data/raw/dataset.csv.dvc` van.

## Architektúra

```mermaid
flowchart LR
    B[bootstrap<br/>egyszeri] -->|első modell| M[(mlflow :5000<br/>SQLite + artifacts)]
    U[felhasználó] -->|/train /predict| A[api :8000<br/>FastAPI]
    A -->|tracking, registry| M
    A -->|logok| L[(requests.db<br/>SQLite volume)]
    D[dashboard :8501<br/>Streamlit] -->|olvas| L
    D -->|drift report| M
```

| Szolgáltatás | Port | Feladat |
|---|---|---|
| `mlflow` | 5000 | tracking szerver + model registry (SQLite backend, artifact volume) |
| `bootstrap` | – | egyszer lefut: adat letöltés/előfeldolgozás, első modell betanítása, kilép |
| `api` | 8000 | `/health`, `/train`, `/predict`, kérések logolása |
| `dashboard` | 8501 | kérésstatisztika, Evidently drift report |

Indulási sorrend: `mlflow` → `bootstrap` → `api` → `dashboard` (`depends_on` + healthcheck).
Az üzleti logika az `src/`-ben van, a Streamlit csak meghívja.

```
src/config.py         config.yaml + környezeti változók, típusos dataclass
src/preprocessing.py  tisztítás, imputálás/kódolás/skálázás transzformer, split
src/training.py       sklearn Pipeline, MLflow run, metrikák, artifactok
src/registry.py       regisztrálás, champion/challenger döntés, alias
src/prediction.py     champion betöltése (verziónként cache-elve)
src/request_log.py    SQLite kérésnapló
src/drift.py          Evidently report
src/bootstrap.py      indulási job
src/api/              FastAPI app és Pydantic sémák
dashboard/app.py      Streamlit (vékony réteg)
```

