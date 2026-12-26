from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from api import main


class FakeModel:
    def predict(self, texts: list[str]) -> list[str]:
        return [
            "Non-Functional" if "encrypt" in text.casefold() else "Functional"
            for text in texts
        ]


@pytest.fixture
def client_with_model(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(
        main,
        "get_model_bundle",
        lambda: main.ModelBundle(model=FakeModel(), version="test-version"),
    )
    return TestClient(main.app)


def test_health_reports_available_model(client_with_model: TestClient) -> None:
    response = client_with_model.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_available": True,
        "model": "FNFC_Requirements_Classifier@champion",
        "model_version": "test-version",
    }


def test_predict_functional_response_schema(client_with_model: TestClient) -> None:
    response = client_with_model.post(
        "/predict", json={"text": "The system shall create a user account."}
    )
    assert response.status_code == 200
    assert response.json() == {
        "prediction": "Functional",
        "model": "FNFC_Requirements_Classifier@champion",
        "model_version": "test-version",
    }


def test_predict_non_functional_response_schema(client_with_model: TestClient) -> None:
    response = client_with_model.post(
        "/predict", json={"text": "The application shall encrypt stored passwords."}
    )
    assert response.status_code == 200
    assert response.json()["prediction"] == "Non-Functional"


@pytest.mark.parametrize(
    "payload",
    [
        {"text": ""},
        {"text": "   \t\n"},
        {"text": 42},
        {"text": ["not", "a", "string"]},
        {"text": "x" * (main.MAX_TEXT_LENGTH + 1)},
    ],
)
def test_invalid_text_is_rejected(payload: dict[str, object]) -> None:
    response = TestClient(main.app).post("/predict", json=payload)
    assert response.status_code == 422


def test_model_unavailable_returns_503(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable() -> main.ModelBundle:
        raise main.ModelUnavailableError("unavailable for test")

    monkeypatch.setattr(main, "get_model_bundle", unavailable)
    client = TestClient(main.app)
    health_response = client.get("/health")
    assert health_response.status_code == 503
    assert health_response.json()["status"] == "unavailable"
    assert health_response.json()["model_available"] is False

    prediction_response = client.post("/predict", json={"text": "A valid requirement."})
    assert prediction_response.status_code == 503
    assert prediction_response.json() == {
        "detail": "Champion model is currently unavailable."
    }


def test_tracking_configuration_uses_container_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str]] = []
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "http://mlflow:5000")
    monkeypatch.setattr(
        main.mlflow,
        "set_tracking_uri",
        lambda uri: calls.append(("tracking", uri)),
    )
    monkeypatch.setattr(
        main.mlflow,
        "set_registry_uri",
        lambda uri: calls.append(("registry", uri)),
    )

    assert main.configure_local_tracking() == "http://mlflow:5000"
    assert calls == [
        ("tracking", "http://mlflow:5000"),
        ("registry", "http://mlflow:5000"),
    ]


@pytest.mark.integration
def test_registered_champion_integration() -> None:
    if os.getenv("RUN_MLFLOW_INTEGRATION") != "1":
        pytest.skip("Set RUN_MLFLOW_INTEGRATION=1 to use the local MLflow registry.")

    main.get_model_bundle.cache_clear()
    client = TestClient(main.app)
    health_response = client.get("/health")
    assert health_response.status_code == 200
    assert health_response.json()["model_available"] is True
    assert health_response.json()["model_version"]

    response = client.post(
        "/predict", json={"text": "The system shall allow a user to export a PDF report."}
    )
    assert response.status_code == 200
    assert response.json()["prediction"] in main.VALID_LABELS
    assert response.json()["model"] == "FNFC_Requirements_Classifier@champion"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"text": None},
    ],
)
def test_missing_or_null_text_is_rejected(payload: dict[str, object]) -> None:
    response = TestClient(main.app).post("/predict", json=payload)
    assert response.status_code == 422


def test_maximum_text_length_is_accepted(client_with_model: TestClient) -> None:
    response = client_with_model.post(
        "/predict",
        json={"text": "x" * main.MAX_TEXT_LENGTH},
    )
    assert response.status_code == 200
    assert response.json()["prediction"] == "Functional"


def test_malformed_json_is_rejected() -> None:
    response = TestClient(main.app).post(
        "/predict",
        content='{"text": ',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
