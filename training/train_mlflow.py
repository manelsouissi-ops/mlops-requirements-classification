"""Train, track, select, and register FNFC text classifiers with local MLflow.

The script intentionally mirrors notebooks/03_FNFC_Model_Training.ipynb:
the processed dataset, split seed, TF-IDF settings, classifiers, and
validation-only selection rule are unchanged.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


EXPERIMENT_NAME = "FNFC_Requirements_Classification"
REGISTERED_MODEL_NAME = "FNFC_Requirements_Classifier"
CHAMPION_ALIAS = "champion"
RANDOM_STATE = 42
CLASS_LABELS = ["Functional", "Non-Functional"]
MINORITY_LABEL = "Non-Functional"
EXPECTED_VALIDATION_MACRO_F1 = {
    "LogisticRegression": 0.8001533304806732,
    "LinearSVC": 0.820199462984273,
}
TFIDF_CONFIG = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 30000,
    "lowercase": True,
    "sublinear_tf": True,
}


@dataclass
class TrackedModel:
    name: str
    pipeline: Pipeline
    run_id: str
    validation_metrics: dict[str, float]
    validation_report: dict[str, Any]


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def configure_mlflow(root: Path) -> tuple[str, str | None]:
    """Configure local SQLite by default or a supplied MLflow tracking server."""
    external_tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if external_tracking_uri:
        mlflow.set_tracking_uri(external_tracking_uri)
        mlflow.set_registry_uri(
            os.getenv("MLFLOW_REGISTRY_URI", external_tracking_uri)
        )
        return external_tracking_uri, None

    database_path = (root / "mlflow.db").resolve()
    artifact_root = (root / "mlruns").resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{database_path.as_posix()}"
    artifact_uri = artifact_root.as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    return tracking_uri, artifact_uri


def get_or_create_experiment(client: MlflowClient, artifact_uri: str | None) -> str:
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        if artifact_uri:
            experiment_id = client.create_experiment(
                EXPERIMENT_NAME, artifact_location=artifact_uri
            )
        else:
            experiment_id = client.create_experiment(EXPERIMENT_NAME)
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(EXPERIMENT_NAME)
    return experiment_id


def load_and_validate_data(root: Path) -> pd.DataFrame:
    data_dir = Path(os.getenv("FNFC_DATA_DIR", root / "data"))
    path = data_dir / "processed" / "FNFC_clean.csv"
    df = pd.read_csv(path, encoding="utf-8")
    expected_columns = ["text", "original_class", "binary_label"]
    if list(df.columns) != expected_columns:
        raise ValueError(f"Expected columns {expected_columns}, found {df.columns.tolist()}")
    if len(df) != 6794:
        raise ValueError(f"Expected 6,794 cleaned rows, found {len(df):,}")
    if df.isna().sum().sum() != 0:
        raise ValueError("Processed dataset contains missing values.")
    if df["text"].astype("string").str.strip().eq("").any():
        raise ValueError("Processed dataset contains blank texts.")
    if set(df["binary_label"]) != set(CLASS_LABELS):
        raise ValueError("Processed dataset has unexpected binary labels.")
    return df


def make_splits(df: pd.DataFrame) -> tuple[pd.Series, ...]:
    x = df["text"]
    y = df["binary_label"]
    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    x_validation, x_test, y_validation, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )
    return x_train, x_validation, x_test, y_train, y_validation, y_test


def build_pipelines() -> dict[str, Pipeline]:
    estimators = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "LinearSVC": LinearSVC(class_weight="balanced", random_state=RANDOM_STATE),
    }
    return {
        name: Pipeline(
            [("tfidf", TfidfVectorizer(**TFIDF_CONFIG)), ("classifier", estimator)]
        )
        for name, estimator in estimators.items()
    }


def evaluate(y_true: pd.Series, y_pred: np.ndarray) -> tuple[dict[str, float], dict[str, Any]]:
    report = classification_report(
        y_true, y_pred, labels=CLASS_LABELS, output_dict=True, zero_division=0
    )
    metrics = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "non_functional_precision": float(report[MINORITY_LABEL]["precision"]),
        "non_functional_recall": float(report[MINORITY_LABEL]["recall"]),
        "non_functional_f1": float(report[MINORITY_LABEL]["f1-score"]),
    }
    return metrics, report


def split_metadata(
    y_train: pd.Series, y_validation: pd.Series, y_test: pd.Series
) -> dict[str, Any]:
    splits = {"train": y_train, "validation": y_validation, "test": y_test}
    return {
        name: {
            "rows": int(len(labels)),
            **{label: int((labels == label).sum()) for label in CLASS_LABELS},
        }
        for name, labels in splits.items()
    }


def log_candidate(
    experiment_id: str,
    name: str,
    pipeline: Pipeline,
    x_train: pd.Series,
    y_train: pd.Series,
    x_validation: pd.Series,
    y_validation: pd.Series,
    split_info: dict[str, Any],
) -> TrackedModel:
    pipeline.fit(x_train, y_train)
    validation_prediction = pipeline.predict(x_validation)
    metrics, report = evaluate(y_validation, validation_prediction)
    classifier = pipeline.named_steps["classifier"]
    run_metadata = {
        "dataset": {"path": "data/processed/FNFC_clean.csv", "rows": 6794},
        "random_state": RANDOM_STATE,
        "split_information": split_info,
        "tfidf_parameters": {**TFIDF_CONFIG, "ngram_range": list(TFIDF_CONFIG["ngram_range"])},
        "classifier_parameters": classifier.get_params(),
        "validation_metrics": metrics,
    }
    with mlflow.start_run(experiment_id=experiment_id, run_name=name) as active_run:
        mlflow.set_tags(
            {
                "project": "FNFC requirements classification",
                "data_scope": "public software requirements; no confidential CONCEPT data",
                "selection_metric": "validation_macro_f1",
                "model_name": name,
            }
        )
        mlflow.log_params(
            {
                "dataset_rows": 6794,
                "random_state": RANDOM_STATE,
                "train_rows": split_info["train"]["rows"],
                "validation_rows": split_info["validation"]["rows"],
                "test_rows": split_info["test"]["rows"],
                "tfidf_ngram_range": "1,2",
                "tfidf_min_df": TFIDF_CONFIG["min_df"],
                "tfidf_max_features": TFIDF_CONFIG["max_features"],
                "tfidf_sublinear_tf": TFIDF_CONFIG["sublinear_tf"],
                "classifier": name,
                "class_weight": "balanced",
                "classifier_parameters": json.dumps(classifier.get_params(), sort_keys=True),
            }
        )
        mlflow.log_metrics({f"validation_{key}": value for key, value in metrics.items()})
        mlflow.log_dict(run_metadata, "metadata/run_metadata.json")
        mlflow.sklearn.log_model(sk_model=pipeline, name="model")
        run_id = active_run.info.run_id
    return TrackedModel(name, pipeline, run_id, metrics, report)


def register_champion(client: MlflowClient, champion: TrackedModel) -> str:
    model_uri = f"runs:/{champion.run_id}/model"
    registered_version = mlflow.register_model(model_uri, REGISTERED_MODEL_NAME)
    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME, CHAMPION_ALIAS, registered_version.version
    )
    resolved = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
    if resolved.version != registered_version.version:
        raise RuntimeError("Champion alias does not point to the newly registered version.")
    return registered_version.version


def main() -> None:
    root = project_root()
    tracking_uri, artifact_uri = configure_mlflow(root)
    client = MlflowClient()
    experiment_id = get_or_create_experiment(client, artifact_uri)
    df = load_and_validate_data(root)
    x_train, x_validation, x_test, y_train, y_validation, y_test = make_splits(df)
    split_info = split_metadata(y_train, y_validation, y_test)

    tracked_models = [
        log_candidate(
            experiment_id,
            name,
            pipeline,
            x_train,
            y_train,
            x_validation,
            y_validation,
            split_info,
        )
        for name, pipeline in build_pipelines().items()
    ]

    discrepancies = {
        item.name: item.validation_metrics["macro_f1"] - EXPECTED_VALIDATION_MACRO_F1[item.name]
        for item in tracked_models
    }
    for name, discrepancy in discrepancies.items():
        print(f"{name} validation macro-F1 discrepancy vs notebook 03: {discrepancy:+.12f}")

    # Selection uses only validation macro-F1. Test data has not been used above.
    champion = max(tracked_models, key=lambda item: item.validation_metrics["macro_f1"])
    selection_rationale = (
        f"{champion.name} selected only by highest validation macro-F1 "
        f"({champion.validation_metrics['macro_f1']:.12f})."
    )

    # This is the single post-selection test evaluation of the champion.
    test_prediction = champion.pipeline.predict(x_test)
    test_metrics, test_report = evaluate(y_test, test_prediction)
    with mlflow.start_run(run_id=champion.run_id):
        mlflow.set_tag("selection_rationale", selection_rationale)
        mlflow.log_metrics({f"test_{key}": value for key, value in test_metrics.items()})
        mlflow.log_dict(
            {"selection_rationale": selection_rationale, "test_metrics": test_metrics,
             "test_classification_report": test_report},
            "metadata/champion_evaluation.json",
        )

    model_version = register_champion(client, champion)
    summary = {
        "tracking_uri": tracking_uri,
        "artifact_uri": artifact_uri,
        "experiment_name": EXPERIMENT_NAME,
        "experiment_id": experiment_id,
        "validation_runs": {
            item.name: {
                "run_id": item.run_id,
                "metrics": item.validation_metrics,
                "macro_f1_discrepancy_vs_notebook_03": discrepancies[item.name],
            }
            for item in tracked_models
        },
        "champion": {
            "name": champion.name,
            "run_id": champion.run_id,
            "registered_model": REGISTERED_MODEL_NAME,
            "version": model_version,
            "alias": CHAMPION_ALIAS,
            "test_metrics": test_metrics,
            "selection_rationale": selection_rationale,
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
