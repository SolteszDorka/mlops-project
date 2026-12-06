"""Pydantic request and response models."""
from datetime import date
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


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


class BookingRecord(BaseModel):
    """One hotel booking: the dataset's feature columns (the target is_canceled is not an input)."""

    model_config = ConfigDict(extra="forbid")

    arrival_date: date = Field(description="Arrival date, ISO format (YYYY-MM-DD)")
    hotel: str = Field(description="City Hotel or Resort Hotel")
    lead_time: int = Field(ge=0, description="Days between booking and arrival")
    stays_in_weekend_nights: int = Field(ge=0)
    stays_in_week_nights: int = Field(ge=0)
    adults: int = Field(ge=0)
    market_segment: str = Field(description="Sales channel, e.g. Online TA, Groups, Direct")
    deposit_type: str = Field(description="No Deposit, Non Refund or Refundable")
    adr: float = Field(description="Average daily rate")


class PredictRequest(BaseModel):
    """One or more bookings to score."""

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

    records: list[BookingRecord] = Field(min_length=1, max_length=1000, description="1-1000 bookings")


class DriftResponse(BaseModel):
    """Drift between the training data and the logged /predict inputs."""

    drift_detected: bool = Field(description="True if at least one feature column drifted")
    drifted_columns: int = Field(description="Number of drifted feature columns")
    share: float = Field(description="Share of drifted feature columns")


class PredictResponse(BaseModel):
    """Predictions in request order and the model version that produced them."""

    predictions: list[Any]
    model_version: int
