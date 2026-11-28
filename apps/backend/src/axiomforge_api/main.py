"""FastAPI application entry point for AXIOMFORGE."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from axiomforge_api import __version__
from axiomforge_api.core.config import get_settings
from axiomforge_api.core.health import HealthReport, evaluate_health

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
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/healthz")
def liveness() -> dict[str, str]:
    """Container liveness probe."""
    return {"status": "alive", "service": "axiomforge-api"}


@app.get("/api/v1/health", response_model=HealthReport)
def readiness() -> HealthReport:
    """Readiness probe reporting live PostgreSQL, Redis, and S3 connectivity."""
    settings = get_settings()
    return evaluate_health(settings)
