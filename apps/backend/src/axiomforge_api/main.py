"""FastAPI application entry point for AXIOMFORGE."""

from __future__ import annotations

import time
import uuid

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from axiomforge_api import __version__
from axiomforge_api.api.v1.auth import router as auth_router
from axiomforge_api.api.v1.datasets import router as datasets_router
from axiomforge_api.api.v1.diagnoses import router as diagnoses_router
from axiomforge_api.api.v1.models import router as models_router
from axiomforge_api.api.v1.projects import router as projects_router
from axiomforge_api.api.v1.regressions import router as regressions_router
from axiomforge_api.api.v1.repairs import router as repairs_router
from axiomforge_api.api.v1.workspaces import router as workspaces_router
from axiomforge_api.core.config import get_settings
from axiomforge_api.core.health import HealthReport, evaluate_health
from axiomforge_api.core.telemetry import get_structured_logger, log_structured, telemetry
from axiomforge_api.workers.celery_app import check_worker_health

_logger = get_structured_logger("axiomforge.api")
_settings = get_settings()

app = FastAPI(
    title="AXIOMFORGE API",
    version=__version__,
    description=(
        "Confounding-Aware Diagnostic Investigation (CADI) platform. "
        "Not certified for safety-critical control."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings.cors_origin_list(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_V1_PREFIX = "/api/v1"
app.include_router(auth_router, prefix=API_V1_PREFIX)
app.include_router(workspaces_router, prefix=API_V1_PREFIX)
app.include_router(projects_router, prefix=API_V1_PREFIX)
app.include_router(models_router, prefix=API_V1_PREFIX)
app.include_router(datasets_router, prefix=API_V1_PREFIX)
app.include_router(diagnoses_router, prefix=API_V1_PREFIX)
app.include_router(repairs_router, prefix=API_V1_PREFIX)
app.include_router(regressions_router, prefix=API_V1_PREFIX)


@app.middleware("http")
async def observability_and_security_headers(request: Request, call_next: object) -> Response:
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    t0 = time.perf_counter()
    try:
        response: Response = await call_next(request)  # type: ignore[operator]
    except Exception as exc:
        telemetry.api_requests_total += 1
        telemetry.api_errors_5xx_total += 1
        log_structured(
            _logger,
            "api.unhandled_exception",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            error=type(exc).__name__,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error.", "request_id": request_id},
            headers={"X-Request-ID": request_id},
        )

    elapsed = time.perf_counter() - t0
    telemetry.api_requests_total += 1
    telemetry.api_latency_seconds_sum += elapsed
    if response.status_code >= 500:
        telemetry.api_errors_5xx_total += 1

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


@app.get("/healthz")
def liveness() -> dict[str, str]:
    """Container liveness probe."""
    return {"status": "alive", "service": "axiomforge-api"}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    """Prometheus-format observability metrics endpoint."""
    return telemetry.render_prometheus()


@app.get("/api/v1/health", response_model=HealthReport)
def readiness() -> HealthReport:
    """Readiness probe reporting live PostgreSQL, Redis, and S3 connectivity."""
    settings = get_settings()
    return evaluate_health(settings)


@app.get("/api/v1/workers/health")
def worker_health() -> dict[str, object]:
    """Celery worker health probe."""
    return check_worker_health()
