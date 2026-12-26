"""Smoke-check the locally registered FNFC champion model with invented inputs."""

from __future__ import annotations

import os
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient


REGISTERED_MODEL_NAME = "FNFC_Requirements_Classifier"
CHAMPION_ALIAS = "champion"
EXPECTED_LABELS = {"Functional", "Non-Functional"}


def configure_mlflow(root: Path) -> str:
    external_tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if external_tracking_uri:
        mlflow.set_tracking_uri(external_tracking_uri)
        mlflow.set_registry_uri(
            os.getenv("MLFLOW_REGISTRY_URI", external_tracking_uri)
        )
        return external_tracking_uri

    database_path = (root / "mlflow.db").resolve()
    tracking_uri = f"sqlite:///{database_path.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    return tracking_uri


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    tracking_uri = configure_mlflow(root)
    client = MlflowClient()
    version = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
    model_uri = f"models:/{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}"
    model = mlflow.sklearn.load_model(model_uri)
    examples = [
        "The system shall let a user export a report as a PDF file.",
        "The application shall encrypt stored passwords using a secure hash.",
        "The service shall remain available during planned maintenance windows.",
    ]
    predictions = model.predict(examples)
    if len(predictions) != len(examples):
        raise AssertionError("Inference did not return one prediction per input.")
    if not set(predictions).issubset(EXPECTED_LABELS):
        raise AssertionError(f"Unexpected labels returned: {set(predictions)}")
    print(f"Tracking URI: {tracking_uri}")
    print(f"Loaded {model_uri}, registry version {version.version}, source run {version.run_id}")
    for text, prediction in zip(examples, predictions, strict=True):
        print(f"{prediction}: {text}")
    print("Registry loading and invented-example inference smoke check passed.")


if __name__ == "__main__":
    main()
