"""FastAPI application entry point for AXIOMFORGE."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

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

API_V1_PREFIX = "/api/v1"
app.include_router(auth_router, prefix=API_V1_PREFIX)
app.include_router(workspaces_router, prefix=API_V1_PREFIX)
app.include_router(projects_router, prefix=API_V1_PREFIX)
app.include_router(models_router, prefix=API_V1_PREFIX)
app.include_router(datasets_router, prefix=API_V1_PREFIX)
app.include_router(diagnoses_router, prefix=API_V1_PREFIX)
app.include_router(repairs_router, prefix=API_V1_PREFIX)
app.include_router(regressions_router, prefix=API_V1_PREFIX)


@app.get("/healthz")
def liveness() -> dict[str, str]:
    """Container liveness probe."""
    return {"status": "alive", "service": "axiomforge-api"}


@app.get("/api/v1/health", response_model=HealthReport)
def readiness() -> HealthReport:
    """Readiness probe reporting live PostgreSQL, Redis, and S3 connectivity."""
    settings = get_settings()
    return evaluate_health(settings)
