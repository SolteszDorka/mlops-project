"""FastAPI application: health and training endpoints."""
from functools import lru_cache

from fastapi import Depends, FastAPI

from src.api.schemas import HealthResponse, TrainRequest, TrainResponse
from src.config import Config, load_config
from src.registry import get_champion, register_and_promote
from src.training import train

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


@app.post("/train", response_model=TrainResponse)
def train_endpoint(request: TrainRequest | None = None, cfg: Config = Depends(get_config)) -> TrainResponse:
    """Train a new model, register it and promote it to champion only if it is not worse."""
    request = request or TrainRequest()
    result = train(cfg, request.params)
    promotion = register_and_promote(cfg, result.model_uri)
    return TrainResponse(
        run_id=result.run_id, metrics=result.metrics, model_version=promotion.version, promoted=promotion.promoted,
    )
