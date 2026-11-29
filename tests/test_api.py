import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, Response

from app.api.routes import health, predict
from app.config import Settings
from app.inference import RetinalPredictor


def missing_model_settings(tmp_path: Path) -> Settings:
    return Settings(
        model_path=tmp_path / "missing.pt",
        metrics_path=tmp_path / "metrics.json",
        device="cpu",
        log_level="INFO",
        max_upload_bytes=1024,
        max_image_pixels=1_000_000,
        api_key=None,
        enable_test_time_augmentation=False,
    )


def request_for(predictor: RetinalPredictor) -> SimpleNamespace:
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(predictor=predictor)), headers={}, state=SimpleNamespace())


def test_health_reports_missing_model_without_crashing(tmp_path: Path) -> None:
    predictor = RetinalPredictor(missing_model_settings(tmp_path))
    predictor.start()
    response = Response()
    payload = health(request_for(predictor), response)
    assert response.status_code == 503
    assert payload.model == "unavailable"


def test_predict_returns_service_unavailable_when_model_is_missing(tmp_path: Path) -> None:
    predictor = RetinalPredictor(missing_model_settings(tmp_path))
    predictor.start()
    coroutine = predict(request_for(predictor), image=None)  # type: ignore[arg-type]
    with pytest.raises(HTTPException) as raised:
        coroutine.send(None)
    assert raised.value.status_code == 503


def test_loaded_model_prediction_when_assets_are_supplied() -> None:
    model_path = os.getenv("RETINA_TEST_MODEL_PATH")
    image_path = os.getenv("RETINA_TEST_IMAGE_PATH")
    if not model_path or not image_path:
        pytest.skip("Set RETINA_TEST_MODEL_PATH and RETINA_TEST_IMAGE_PATH to run the checkpoint integration test.")
    settings = Settings(
        model_path=Path(model_path),
        metrics_path=Path(os.getenv("RETINA_TEST_METRICS_PATH", "evaluation/segmentation_metrics.json")),
        device="cpu",
        log_level="INFO",
        max_upload_bytes=20 * 1024 * 1024,
        max_image_pixels=40_000_000,
        api_key=None,
        enable_test_time_augmentation=False,
    )
    predictor = RetinalPredictor(settings)
    predictor.start()
    assert predictor.available, predictor.load_error
    payload = predictor.predict(Path(image_path).read_bytes())
    assert payload.model_name == "ResNet18UNet"
    assert 0 <= payload.mean_vessel_probability <= 1
    assert payload.processing_time_ms >= 0
    assert payload.segmentation_mask
