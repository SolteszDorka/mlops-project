"""FastAPI application: health and training endpoints."""
from functools import lru_cache

from fastapi import Depends, FastAPI

from src.api.schemas import HealthResponse
from src.config import Config, load_config
from src.registry import get_champion

app = FastAPI(title="MLOps API", version="1.0.0")


@lru_cache
def get_config() -> Config:
    """Load config.yaml once per process; tests override this dependency."""
    return load_config()


@app.get("/health", response_model=HealthResponse)
def health(cfg: Config = Depends(get_config)) -> HealthResponse:
    """Report service status and the current champion version."""
    champion = get_champion(cfg)
    return HealthResponse(status="ok", champion_version=int(champion.version) if champion else None)
