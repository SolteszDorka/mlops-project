"""Pydantic request and response models."""
from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Service status and current champion."""

    status: str
    champion_version: int | None = Field(None, description="Champion model version, null before the first training")


class TrainRequest(BaseModel):
    """Optional hyperparameter overrides for one training run."""

    params: dict[str, Any] = Field(default_factory=dict, description="Overrides for model.params in config.yaml")


class TrainResponse(BaseModel):
    """Outcome of POST /train."""

    run_id: str
    metrics: dict[str, float]
    model_version: int
    promoted: bool
