"""Idempotently initialize the Compose MLflow registry from the public FNFC CSV."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient


MODEL_NAME = "FNFC_Requirements_Classifier"
MODEL_ALIAS = "champion"


def configure_mlflow() -> None:
    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(os.getenv("MLFLOW_REGISTRY_URI", tracking_uri))


def champion_exists() -> bool:
    try:
        MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    except Exception:
        return False
    return True


def main() -> None:
    configure_mlflow()
    if champion_exists():
        print("A registered champion already exists; initialization is skipped.")
        return

    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment.setdefault("FNFC_DATA_DIR", "/data")
    print("No registered champion found. Preparing public data and training models.")
    subprocess.run(
        [sys.executable, str(root / "training" / "prepare_fnfc_data.py")],
        check=True,
        env=environment,
    )
    subprocess.run(
        [sys.executable, str(root / "training" / "train_mlflow.py")],
        check=True,
        env=environment,
    )
    if not champion_exists():
        raise RuntimeError("Initialization completed without registering a champion.")
    print("MLflow champion initialization completed.")


if __name__ == "__main__":
    main()
