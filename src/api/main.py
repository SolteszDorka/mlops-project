"""FastAPI application: /health, /train, /predict and /drift."""
import logging
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.api.schemas import (
    DriftResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    TrainRequest,
    TrainResponse,
)
from src.config import Config, load_config
from src.drift import NotEnoughDataError, generate_report
from src.request_log import log_predictions, log_predictions_artifact, log_train
from src.prediction import NoChampionError, predict
from src.registry import get_champion, register_and_promote
from src.training import train

logger = logging.getLogger(__name__)
app = FastAPI(
    title="MLOps API",
    version="1.0.0",
    description="Train models and promote them to champion only when they are at least as good.",
)


@lru_cache
def get_config() -> Config:
    """Load config.yaml once per process; tests override this dependency."""
    return load_config()


@app.get("/health", response_model=HealthResponse, summary="Service status and champion version")
def health(cfg: Config = Depends(get_config)) -> HealthResponse:
    """Report service status and the current champion version."""
    champion = get_champion(cfg)
    return HealthResponse(status="ok", champion_version=int(champion.version) if champion else None)


@app.post(
    "/train",
    response_model=TrainResponse,
    summary="Train, register and (maybe) promote a model",
    responses={409: {"description": "Processed data missing"}, 422: {"description": "Invalid hyperparameters"}},
)
def train_endpoint(request: TrainRequest | None = None, cfg: Config = Depends(get_config)) -> TrainResponse:
    """Train a new model, register it and promote it to champion only if it is not worse."""
    request = request or TrainRequest()
    try:
        result = train(cfg, request.params)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=f"processed data missing, run preprocessing first: {exc}") from exc
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"invalid training parameters: {exc}") from exc
    promotion = register_and_promote(cfg, result.model_uri)
    response = TrainResponse(
        run_id=result.run_id, metrics=result.metrics, model_version=promotion.version, promoted=promotion.promoted,
    )
    client = MlflowClient(cfg.mlflow.tracking_uri)
    client.log_dict(result.run_id, request.model_dump(), "train_request.json")
    client.log_dict(result.run_id, response.model_dump(), "train_response.json")
    log_train(cfg.request_db, request.params, response.run_id, response.model_dump())
    return response


@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Predict with the champion model",
    responses={503: {"description": "No champion model yet"}, 422: {"description": "Invalid or incomplete records"}},
)
def predict_endpoint(request: PredictRequest, cfg: Config = Depends(get_config)) -> PredictResponse:
    """Predict for one or more records using the current champion model."""
    records = [record.model_dump(mode="json") for record in request.records]
    try:
        predictions, version = predict(cfg, records)
    except NoChampionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:  # defensive: values the schema accepts but the pipeline cannot use
        raise HTTPException(status_code=422, detail=f"invalid records: {exc}") from exc
    log_predictions(cfg.request_db, records, predictions, version)
    try:
        log_predictions_artifact(cfg, version, records, predictions)
    except MlflowException:  # the answer is already computed; a tracking hiccup must not fail the request
        logger.warning("could not log predict artifact to MLflow", exc_info=True)
    return PredictResponse(predictions=predictions, model_version=version)


@app.post(
    "/drift",
    response_model=DriftResponse,
    summary="Evidently drift report: training data vs. logged requests",
    responses={409: {"description": "Not enough logged predictions yet"}},
)
def drift_endpoint(cfg: Config = Depends(get_config)) -> DriftResponse:
    """Write the HTML drift report (and attach it to the champion run); return the summary."""
    try:
        summary = generate_report(cfg)
    except NotEnoughDataError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    drifted = int(summary["drifted_columns"])
    return DriftResponse(drift_detected=drifted > 0, drifted_columns=drifted, share=float(summary["share"]))
