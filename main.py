"""ASGI entry point for the standalone Retina inference service."""
from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import time
import uuid
from typing import Awaitable, Callable

from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool

from app.api.routes import router
from app.config import Settings
from app.inference import RetinalPredictor
from app.utils.logging import configure_logging


class RequestContextMiddleware:
    """Lightweight ASGI request correlation without buffering request/response bodies."""

    def __init__(self, app: Callable[..., Awaitable[None]], logger: logging.Logger) -> None:
        self.app = app
        self.logger = logger

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers", []))
        request_id = headers.get(b"x-request-id", b"").decode("latin-1") or uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        started = time.perf_counter()
        status_code = 500

        async def send_with_context(message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                message["headers"].append((b"x-request-id", request_id.encode("ascii")))
            await send(message)

        try:
            await self.app(scope, receive, send_with_context)
        finally:
            self.logger.info(
                "request_completed request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
                request_id,
                scope.get("method", "unknown"),
                scope.get("path", "unknown"),
                status_code,
                (time.perf_counter() - started) * 1000,
            )


def create_app(settings: Settings | None = None) -> FastAPI:
    runtime_settings = settings or Settings.from_environment()
    configure_logging(runtime_settings.log_level)
    logger = logging.getLogger(__name__)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        predictor = RetinalPredictor(runtime_settings)
        await run_in_threadpool(predictor.start)
        application.state.predictor = predictor
        if predictor.available:
            logger.info("model_loaded name=%s path=%s", predictor.loaded.model_name if predictor.loaded else "unknown", runtime_settings.model_path)
        else:
            logger.error("model_unavailable detail=%s", predictor.load_error)
        yield

    application = FastAPI(title="Retina Inference Service", version="1.0.0", lifespan=lifespan)
    application.add_middleware(RequestContextMiddleware, logger=logger)
    application.include_router(router)
    return application


app = create_app()
