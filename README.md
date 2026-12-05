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

## Telepítés és indítás

```
git clone https://github.com/SolteszDorka/mlops-project.git
cd mlops-project
cp .env.example .env
docker compose up --build
```

Ha minden `healthy`, a `/predict` azonnal működik (a bootstrap betanította az első modellt; ha a nyers CSV nincs
meg, a `data.raw_url`-ről letölti). MLflow: http://localhost:5000, Swagger: http://localhost:8000/docs,
dashboard: http://localhost:8501.

### Saját GitHub PAT beállítása (mindenki a sajátját)

1. GitHub → Settings → Developer settings → Fine-grained personal access tokens → Generate new token.
   Repository access: csak ez a repo. Jogosultságok: Contents, Pull requests, Workflows (Read and write), Metadata (Read).
2. `cp .env.example .env`, majd a `.env`-be: `GH_TOKEN=<saját token>`. A `gh` CLI automatikusan használja.
3. Git identitás repo szinten: `git config user.name "..."` és `git config user.email "..."`.
4. `make whoami` kiírja a bejelentkezett GitHub-felhasználót és a git e-mailt; munka előtt ellenőrizd.
5. A `.env` a `.gitignore`-ban van, a pre-commit gitleaks hook megakadályozza, hogy token kerüljön commitba.

### Fejlesztői környezet

```
python -m venv .venv && source .venv/bin/activate     # Python 3.11
pip install -r requirements-dev.txt
pre-commit install
make test      # pytest + coverage (küszöb 95%)
make lint      # flake8 + pyright
dvc pull       # nyers dataset a DVC remote-ból (ha elérhető)
dvc repro      # preprocess -> train
```

A DVC remote egy lokális mappa a repo mellett (`../dvc-storage`). Tiszta klónon ez nincs meg, ezért a bootstrap
a `data.raw_url`-ről is be tudja tölteni az adatot.

## API használat és automatikus minőségvédelem

```
curl localhost:8000/health
curl -X POST localhost:8000/train -H 'content-type: application/json' -d '{"params": {"n_estimators": 200}}'
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"records": [{"Pclass": 3, "Sex": "male", "Age": 22, "SibSp": 1, "Parch": 0, "Fare": 7.25, "Embarked": "S"}]}'
```

- `POST /train` (opcionális hiperparaméterek): új modellverziót regisztrál, a **holdout** teszthalmazon (fix seed: 42)
  összeveti a `champion` aliasú verzióval, és csak akkor állítja át az aliast, ha legalább olyan jó
  (`model.primary_metric`, `model.greater_is_better` a configban). A döntés a runon is látszik
  (`promotion=accepted|rejected`). Válasz: `run_id`, `metrics`, `model_version`, `promoted`.
- `POST /predict` (1–1000 rekord): mindig a `champion` alias által mutatott verziót használja (az aliast
  feloldja, majd azt a verziót tölti be és cache-eli, így egy közben történő promóció sem keveri össze a kettőt). Champion nélkül 503, hiányzó
  oszlopnál 422 érthető hibával.
- Minden kérés a `requests.db`-be kerül; a predict logok az adott modell MLflow runjához is csatolva vannak.
- Drift szimulálása: `python -m scripts.simulate_traffic` (kb. 300 kérés eltolt értékekkel), majd a dashboardon
  a **Report generálása** gomb.

## Screenshotok

| | |
|---|---|
| ![predict](docs/screenshots/api_predict_swagger.png) | ![train](docs/screenshots/api_train_swagger.png) |
| ![experiments](docs/screenshots/mlflow_experiments.png) | ![run](docs/screenshots/mlflow_run.png) |
| ![registry](docs/screenshots/mlflow_registry.png) | ![evidently](docs/screenshots/streamlit_evidently.png) |
| ![compose](docs/screenshots/docker_compose_ps.png) | ![ci](docs/screenshots/github_actions.png) |

Újragenerálás futó `docker compose up` mellett: `pip install playwright && playwright install chromium`, majd
`python -m scripts.take_screenshots`. A `docker_compose_ps.png` a `docker compose ps` kimenetéből készült kép
(`docs/screenshots/docker_compose_ps.txt`), a `github_actions.png` a publikus Actions oldal képernyőképe.

## MI-használat

A projekt kódját, teszteit, CI-konfigurációját és dokumentációját MI-kódoló asszisztens írta a csapat utasításai
alapján. Az eszköz neve beadás előtt kitöltendő: **[eszköz neve]**. Az asszisztens futtatta a teszteket, a lintert,
a típusellenőrzést és a `docker compose up` folyamatot, a screenshotokat a `scripts/take_screenshots.py` készítette.
A pull request review-k szövegét is az asszisztens fogalmazta; a review-kat a másik GitHub-fiókból, a fiók
tulajdonosának megbízásából küldte be, a megjegyzések a kód tényleges olvasásán alapulnak.
Kézi ellenőrzés (a csapatnak beadás előtt végig kell csinálnia és itt rögzítenie): a rendszer indítása tiszta
klónból, a champion/challenger viselkedés kipróbálása az MLflow felületén, a drift report átnézése.

## Ismert hibák és vállalt technikai adósság

- **Review-k:** a branchek PR-ekkel és merge committal kerültek be, de az első kilenc PR (#1–#9) review-ja a
  merge után lett beküldve, nem előtte. A branch protection (1 jóváhagyás, zöld CI) a #10 PR-tól él, a repo
  tulajdonosa megkerülheti.
- **Champion metrika elavulhat:** az összehasonlítás a champion tanításkor logolt metrikáját használja; ha a
  holdout halmaz változik, újra kell tanítani.
- **Versenyhelyzet:** két egyidejű `/train` ugyanarra az aliasra versenyezhet; a `/train` szinkron, a tanítás idejére
  lefoglal egy workert.
- **Modellformátum:** a modell cloudpickle-lel mentődik (a skops elutasítja a fa modelleket); csak a saját,
  megbízható MLflow szerverről szabad betölteni.
- **Csak osztályozás:** a metrikák és a stratifikált split osztályozásra készültek.
- **Függőségek:** az Evidently 0.7 nem importálható pandas 3-mal, ezért `pandas==2.3.3`; a pinek Python 3.11-re
  (`numpy==2.4.6`) készültek.
- **Drift küszöb:** legalább 30 logolt predikció kell a reporthoz (`MIN_ROWS`).
- **DVC remote:** lokális mappa, CI-ban és tiszta klónon nem elérhető (a `data.raw_url` tartalék).
- **Airflow és Pyright strict (opcionális +5%)** nincs megvalósítva.
