"""FastAPI service for the locally registered FNFC MLflow champion model."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
from typing import Literal

import mlflow
import mlflow.pyfunc
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from mlflow import MlflowClient
from pydantic import BaseModel, Field, field_validator


MODEL_NAME = "FNFC_Requirements_Classifier"
MODEL_ALIAS = "champion"
MODEL_URI = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
MAX_TEXT_LENGTH = 10_000
VALID_LABELS = {"Functional", "Non-Functional"}


class ModelUnavailableError(RuntimeError):
    """Raised when the local registry or champion model cannot be loaded."""


class ModelBundle:
    """The cached pyfunc model and its resolved registry version."""

    def __init__(self, model: object, version: str) -> None:
        self.model = model
        self.version = version


class PredictionRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_TEXT_LENGTH,
        description="A non-empty software requirement statement.",
    )

    @field_validator("text", mode="before")
    @classmethod
    def validate_text(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("text must be a string")
        stripped = value.strip()
        if not stripped:
            raise ValueError("text must not be empty or whitespace-only")
        return stripped


class PredictionResponse(BaseModel):
    prediction: Literal["Functional", "Non-Functional"]
    model: str
    model_version: str


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    model_available: bool
    model: str
    model_version: str | None = None


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def configure_local_tracking() -> str:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri is None:
        database_path = (project_root() / "mlflow.db").resolve()
        tracking_uri = f"sqlite:///{database_path.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(os.getenv("MLFLOW_REGISTRY_URI", tracking_uri))
    return tracking_uri


@lru_cache(maxsize=1)
def get_model_bundle() -> ModelBundle:
    """Load the champion once per process from the local persistent registry."""
    try:
        configure_local_tracking()
        client = MlflowClient()
        version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
        model = mlflow.pyfunc.load_model(MODEL_URI)
        return ModelBundle(model=model, version=str(version.version))
    except Exception as error:
        raise ModelUnavailableError("Champion model is unavailable.") from error


app = FastAPI(
    title="FNFC Requirements Classification API",
    version="1.0.0",
    description="Predicts Functional or Non-Functional labels using the MLflow champion.",
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse | JSONResponse:
    try:
        bundle = get_model_bundle()
    except ModelUnavailableError:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unavailable",
                "model_available": False,
                "model": f"{MODEL_NAME}@{MODEL_ALIAS}",
                "model_version": None,
            },
        )
    return HealthResponse(
        status="ok",
        model_available=True,
        model=f"{MODEL_NAME}@{MODEL_ALIAS}",
        model_version=bundle.version,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    try:
        bundle = get_model_bundle()
    except ModelUnavailableError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Champion model is currently unavailable.",
        ) from error

    try:
        prediction = str(bundle.model.predict([request.text])[0])
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Champion model is currently unavailable.",
        ) from error

    if prediction not in VALID_LABELS:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Champion model returned an unsupported label.",
        )
    return PredictionResponse(
        prediction=prediction,
        model=f"{MODEL_NAME}@{MODEL_ALIAS}",
        model_version=bundle.version,
    )
