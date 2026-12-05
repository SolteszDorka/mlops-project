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

