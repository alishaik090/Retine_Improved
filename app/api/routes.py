"""REST endpoints for health and one-image prediction."""
from __future__ import annotations

import logging
import secrets

from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile
from starlette.concurrency import run_in_threadpool

from app.inference import RetinalPredictor
from app.model.errors import ModelLoadError

from .health import health_response
from .schemas import HealthResponse, PredictionResponse


router = APIRouter()
logger = logging.getLogger(__name__)
UPLOAD_CHUNK_BYTES = 1024 * 1024


def _predictor(request: Request) -> RetinalPredictor:
    return request.app.state.predictor


@router.get("/health", response_model=HealthResponse)
def health(request: Request, response: Response) -> HealthResponse:
    payload = health_response(_predictor(request))
    if payload.status != "healthy":
        response.status_code = 503
    return payload


@router.post("/v1/predict", response_model=PredictionResponse)
async def predict(request: Request, image: UploadFile = File(...)) -> PredictionResponse:
    predictor = _predictor(request)
    if not predictor.available:
        raise HTTPException(status_code=503, detail=predictor.load_error or "Model is not loaded.")
    _require_api_key(request)
    content = await _read_limited_upload(request, image, predictor.settings.max_upload_bytes)
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    try:
        prediction = await run_in_threadpool(predictor.predict, content)
        return PredictionResponse(**prediction.__dict__)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except ModelLoadError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        logger.exception("prediction_failed request_id=%s", getattr(request.state, "request_id", "unknown"))
        raise HTTPException(status_code=500, detail="Prediction failed. Consult service logs for the request context.") from error


def _require_api_key(request: Request) -> None:
    expected = _predictor(request).settings.api_key
    if expected and not secrets.compare_digest(request.headers.get("X-API-Key", ""), expected):
        raise HTTPException(status_code=401, detail="A valid X-API-Key header is required.")


async def _read_limited_upload(request: Request, image: UploadFile, maximum: int) -> bytes:
    advertised_size = request.headers.get("content-length")
    if advertised_size and advertised_size.isdigit() and int(advertised_size) > maximum + UPLOAD_CHUNK_BYTES:
        raise HTTPException(status_code=413, detail="The uploaded image exceeds the configured size limit.")
    content = bytearray()
    while chunk := await image.read(UPLOAD_CHUNK_BYTES):
        content.extend(chunk)
        if len(content) > maximum:
            raise HTTPException(status_code=413, detail="The uploaded image exceeds the configured size limit.")
    return bytes(content)
