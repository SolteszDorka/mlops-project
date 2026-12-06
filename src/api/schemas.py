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


class PredictRequest(BaseModel):
    """One or more raw records, keyed by the dataset's feature columns."""

    model_config = {
        "json_schema_extra": {
            "examples": [{"records": [
                {
                    "arrival_date": "2016-12-02", "hotel": "Resort Hotel", "lead_time": 203,
                    "stays_in_weekend_nights": 2, "stays_in_week_nights": 5, "adults": 2,
                    "market_segment": "Direct", "deposit_type": "No Deposit", "adr": 66.8,
                },
            ]}],
        },
    }

    records: list[dict[str, Any]] = Field(
        min_length=1, max_length=1000, description="1-1000 records with the dataset's feature columns",
    )


class PredictResponse(BaseModel):
    """Predictions in request order and the model version that produced them."""

    predictions: list[Any]
    model_version: int
