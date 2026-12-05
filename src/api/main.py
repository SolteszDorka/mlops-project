"""FastAPI application: health and training endpoints."""
from functools import lru_cache

from fastapi import FastAPI

from src.config import Config, load_config

app = FastAPI(title="MLOps API", version="1.0.0")


@lru_cache
def get_config() -> Config:
    """Load config.yaml once per process; tests override this dependency."""
    return load_config()
