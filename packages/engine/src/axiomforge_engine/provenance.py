"""Reproducibility and runtime provenance tracking for AXIOMFORGE."""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

TRACKED_LIBRARIES: tuple[str, ...] = (
    "numpy",
    "scipy",
    "pydantic",
    "pyarrow",
    "arviz",
    "jax",
    "numpyro",
)


def get_runtime_versions() -> dict[str, str]:
    """Return exact installed versions of Python and core scientific libraries."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in TRACKED_LIBRARIES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def canonical_sha256(payload: str) -> str:
    """Compute deterministic SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class RunProvenance(BaseModel):
    """Immutable provenance record attached to every scientific run."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0.0"
    engine_version: str = "0.1.0"
    seed: int
    model_id: str
    model_version: str
    model_sha256: str
    config_sha256: str
    solver_settings: dict[str, Any] = Field(default_factory=dict)
    library_versions: dict[str, str] = Field(default_factory=get_runtime_versions)
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
