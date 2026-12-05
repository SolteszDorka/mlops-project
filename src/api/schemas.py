"""Pydantic request and response models."""
from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Service status and current champion."""

    status: str
    champion_version: int | None = Field(None, description="Champion model version, null before the first training")


class TrainRequest(BaseModel):
    """Optional hyperparameter overrides for one training run."""

    params: dict[str, Any] = Field(
        default_factory=dict,
        description="Overrides for model.params in config.yaml",
        examples=[{"n_estimators": 200, "max_depth": 8}],
    )


class TrainResponse(BaseModel):
    """Outcome of POST /train."""

    run_id: str = Field(description="MLflow run id of this training")
    metrics: dict[str, float] = Field(description="Holdout metrics logged on the run")
    model_version: int = Field(description="Registered model version created by this run")
    promoted: bool = Field(description="True if this version became the champion")
