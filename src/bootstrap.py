"""Start-up job: make sure data and a first champion model exist, then exit."""
import urllib.request
from pathlib import Path

from src.config import Config, load_config
from src.preprocessing import run as preprocess
from src.registry import get_champion, register_and_promote
from src.training import train


def ensure_raw_data(cfg: Config) -> None:
    """Download the raw dataset from data.raw_url when it is not on disk (clean clone, no dvc pull)."""
    path = Path(cfg.data.raw_path)
    if path.exists():
        return
    if not cfg.data.raw_url:
        raise FileNotFoundError(f"{path} missing and data.raw_url not set; run `dvc pull`")
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(cfg.data.raw_url, path)


def bootstrap(cfg: Config) -> None:
    """Prepare data and train the first model unless a champion already exists."""
    if not (Path(cfg.data.processed_dir) / "train.csv").exists():
        ensure_raw_data(cfg)
        preprocess(cfg)
    if get_champion(cfg) is None:
        register_and_promote(cfg, train(cfg).model_uri)


if __name__ == "__main__":
    bootstrap(load_config())
