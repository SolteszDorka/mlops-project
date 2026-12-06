# MLOps féléves projekt

Egyetlen `docker compose up` paranccsal induló MLOps rendszer táblázatos adatra: előfeldolgozás (DVC), tanítás és
model registry MLflow-val, FastAPI REST API (`/train`, `/predict`), kérés- és predikciólogolás SQLite-ba,
Evidently drift report Streamlit dashboardon, GitHub Actions CI.
A modell jósága nem számít: a rendszer **automatikusan megakadályozza a romlást**, az új modell csak akkor kerül
élesbe (champion alias), ha legalább olyan jó, mint a jelenlegi.

## Dataset és célváltozó

Hotel booking minta (`hotel_booking_mlsecops_sample.csv`, 3000 foglalás, 10 oszlop), bináris osztályozás.
Célváltozó: `is_canceled`, vagyis lemondta-e a vendég a foglalást (a sorok ~39%-a lemondás).

| Oszlop | Jelentés |
|---|---|
| `arrival_date` | érkezés dátuma (ISO formátum) |
| `hotel` | `City Hotel` vagy `Resort Hotel` |
| `lead_time` | a foglalás és az érkezés között eltelt napok |
| `stays_in_weekend_nights`, `stays_in_week_nights` | hétvégi és hétköznapi éjszakák száma |
| `adults` | felnőttek száma |
| `market_segment` | értékesítési csatorna (pl. `Online TA`, `Groups`, `Direct`) |
| `deposit_type` | előleg típusa (`No Deposit`, `Non Refund`, `Refundable`) |
| `adr` | átlagos napi ár |

Előfeldolgozás (`src/preprocessing.py`):
- a duplikált sorok kiszűrése, ebben a mintában 219 sor, így 2781 marad;
- az `arrival_date`-ből év, hónap és a hét napja feature lesz;
- a kategorikus oszlopok one-hot kódolást kapnak, a numerikusak skálázást;
- a hiányzó értékeket pótolja (ebben a mintában nincs ilyen, de a pipeline kezeli);
- fix seedű (42), stratifikált 80/20 split: `data/processed/train.csv` (2224 sor) és `test.csv` (557 sor).

A dátumbontás, a kódolás és a skálázás a tanított sklearn Pipeline része, ezért a `/predict` a nyers oszlopokat várja.
A célváltozó és az elérési út a `config.yaml`-ból jön (`data.target`, `data.raw_path`).
A nyers CSV-t DVC követi, a gitben csak a `data/raw/dataset.csv.dvc` van. Tiszta klónban a bootstrap a repo
`dataset-v1` release-éből tölti le (`data.raw_url`).

## Architektúra

```mermaid
flowchart LR
    B[bootstrap<br/>egyszeri] -->|első modell| M[(mlflow :5000<br/>SQLite + artifacts)]
    U[felhasználó] -->|/train /predict| A[api :8000<br/>FastAPI]
    A -->|tracking, registry| M
    A -->|logok| L[(requests.db<br/>SQLite volume)]
    D[dashboard :8501<br/>Streamlit] -->|olvas| L
    D -->|drift report| M
    F[airflow :8080<br/>napi DAG] -->|/drift, majd /train| A
```

| Szolgáltatás | Port | Feladat |
|---|---|---|
| `mlflow` | 5000 | tracking szerver + model registry (SQLite backend, artifact volume) |
| `bootstrap` | – | egyszer lefut: adat letöltés/előfeldolgozás, első modell betanítása, kilép |
| `api` | 8000 | `/health`, `/train`, `/predict`, kérések logolása |
| `dashboard` | 8501 | kérésstatisztika, Evidently drift report |
| `airflow` | 8080 | `drift_retrain` DAG: naponta drift report, drift esetén `/train` |

Indulási sorrend: `mlflow` → `bootstrap` → `api` → `dashboard` és `airflow` (`depends_on` + healthcheck).
Az üzleti logika az `src/`-ben van, a Streamlit és az Airflow csak meghívja.

```
src/config.py         config.yaml + környezeti változók, típusos dataclass
src/preprocessing.py  tisztítás, imputálás/kódolás/skálázás transzformer, split
src/training.py       sklearn Pipeline, MLflow run, metrikák, artifactok
src/registry.py       regisztrálás, champion/challenger döntés, alias
src/prediction.py     champion betöltése (verziónként cache-elve)
src/request_log.py    SQLite kérésnapló
src/drift.py          Evidently report
src/bootstrap.py      indulási job
src/orchestration.py  a DAG lépései (API-hívások, csak standard library)
src/api/              FastAPI app és Pydantic sémák
dashboard/app.py      Streamlit (vékony réteg)
dags/drift_retrain.py Airflow DAG (vékony réteg)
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
dashboard: http://localhost:8501, Airflow: http://localhost:8080.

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
make lint      # flake8 + pyright (strict mód)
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
  -d '{"records": [{"arrival_date": "2016-12-02", "hotel": "Resort Hotel", "lead_time": 203,
       "stays_in_weekend_nights": 2, "stays_in_week_nights": 5, "adults": 2,
       "market_segment": "Direct", "deposit_type": "No Deposit", "adr": 66.8}]}'
```

- `POST /train` (opcionális hiperparaméterek): új modellverziót regisztrál, a **holdout** teszthalmazon (fix seed: 42)
  összeveti a `champion` aliasú verzióval, és csak akkor állítja át az aliast, ha legalább olyan jó
  (`model.primary_metric`, `model.greater_is_better` a configban). A döntés a runon is látszik
  (`promotion=accepted|rejected`). Válasz: `run_id`, `metrics`, `model_version`, `promoted`.
- `POST /predict` (1–1000 rekord): a rekordokat a `BookingRecord` Pydantic séma validálja, amely a dataset
  9 feature-oszlopából készült (`src/api/schemas.py`). Hiányzó, ismeretlen vagy hibás mező (például nem létező dátum,
  negatív éjszakaszám) esetén 422 a válasz. A predikció mindig a `champion` alias által mutatott verzióval készül:
  az API feloldja az aliast, azt a verziót tölti be és cache-eli, így egy közben lezajló promóció sem keveri össze a
  kettőt. Champion nélkül 503.
- Minden kérés a `requests.db`-be kerül; a predict logok az adott modell MLflow runjához is csatolva vannak.
- Drift szimulálása: `python -m scripts.simulate_traffic` 300 rekordot küld 30 kérésben (kérésenként 10), a teszthalmaz
  numerikus oszlopait eltolva. Utána a dashboardon a **Report generálása** gomb.
- `POST /drift`: elkészíti az Evidently reportot (HTML + a champion runjához csatolva), és visszaadja, hány
  feature-oszlop driftelt (`drift_detected`, `drifted_columns`, `share`). 30-nál kevesebb logolt predikciónál 409.

### Airflow DAG

A `dags/drift_retrain.py` DAG naponta (`@daily`) fut, két taskkal:

1. `check_drift`: meghívja a `POST /drift` végpontot. Ha egy oszlop sem driftelt, vagy még nincs elég logolt
   kérés (409), a DAG itt megáll (`short_circuit`), a tanítás kimarad.
2. `train`: meghívja a `POST /train` végpontot; a champion/challenger döntést az API hozza meg, ugyanúgy, mint kézi
   tanításnál.

A DAG csak az `src/orchestration.py` függvényeit hívja, amelyek kizárólag HTTP-n érik el az API-t, így az Airflow
image-be nem kell semmit telepíteni. Az API címét az `API_URL` környezeti változó adja (compose-ban
`http://api:8000`). Kézi indítás: az Airflow felületen a **Trigger** gomb, vagy
`docker compose exec airflow airflow dags trigger drift_retrain`.

## Screenshotok

| | |
|---|---|
| ![predict](docs/screenshots/api_predict_swagger.png) | ![train](docs/screenshots/api_train_swagger.png) |
| ![experiments](docs/screenshots/mlflow_experiments.png) | ![run](docs/screenshots/mlflow_run.png) |
| ![registry](docs/screenshots/mlflow_registry.png) | ![evidently](docs/screenshots/streamlit_evidently.png) |
| ![compose](docs/screenshots/docker_compose_ps.png) | ![ci](docs/screenshots/github_actions.png) |
| ![airflow](docs/screenshots/airflow_dag.png) | |

Újragenerálás futó `docker compose up` mellett: `pip install playwright && playwright install chromium`, majd
`python -m scripts.take_screenshots`. A `docker_compose_ps.png` a `docker compose ps` kimenetéből készült kép
(`docs/screenshots/docker_compose_ps.txt`), a `github_actions.png` a publikus Actions oldal képernyőképe.

## MI-használat

A projekthez a **Claude Code** MI-kódoló asszisztenst használtuk: ezzel készült a kód, a tesztek, a
CI-konfiguráció és a dokumentáció, és a pull request review-k szövegét is ezzel fogalmaztuk meg.
A minőséget automatikus ellenőrzések biztosítják: pytest coverage-küszöbbel, flake8, pyright, pre-commit hookok,
CI minden PR-en, a screenshotokat pedig a `scripts/take_screenshots.py` készíti futó `docker compose up` mellett.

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
- **DVC remote:** lokális mappa, CI-ban és tiszta klónon nem elérhető; ilyenkor a `dataset-v1` release a forrás.
- **Airflow:** a `standalone` mód (SQLite, egy konténer) és a bejelentkezés nélküli admin hozzáférés
  (`SIMPLE_AUTH_MANAGER_ALL_ADMINS`) csak lokális demóra való, éles telepítéshez külön adatbázis és hitelesítés kell.
- **Pyright strict:** a sklearn és az Evidently nem ad típusinformációt, ezért ezeknél az importoknál és
  hívásoknál szabályra szűkített `# pyright: ignore[...]` áll, az eredmény pedig explicit típust kap.
