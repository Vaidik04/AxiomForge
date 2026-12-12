"""Production-hardening tests: secret validation, security headers, signed downloads & caps."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from axiomforge_api.core.config import Settings
from axiomforge_api.core.security import create_signed_token
from axiomforge_api.db.models import Base
from axiomforge_api.db.session import get_db
from axiomforge_api.main import app


@pytest.fixture()
def prod_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    db_file = tmp_path / "test_prod.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    testing_session = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    def override_db() -> Generator[Session, None, None]:
        db = testing_session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_db
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()
    engine.dispose()


@pytest.mark.security
def test_production_env_rejects_default_secret_key() -> None:
    with pytest.raises(ValueError, match="AXIOMFORGE_SECRET_KEY"):
        Settings(axiomforge_env="production")

    cfg = Settings(
        axiomforge_env="production",
        axiomforge_secret_key="a_very_strong_production_secret_key_over_32_chars",
    )
    assert cfg.axiomforge_env == "production"


@pytest.mark.security
def test_security_headers_request_id_and_signed_download_roundtrip(
    prod_client: TestClient,
) -> None:
    health = prod_client.get("/healthz")
    assert health.status_code == 200
    assert "X-Request-ID" in health.headers
    assert health.headers["X-Content-Type-Options"] == "nosniff"
    assert health.headers["X-Frame-Options"] == "DENY"

    # Tampered or expired signed download token is rejected with 401
    expired_dl = create_signed_token({"key": "some/file.parquet"}, ttl_seconds=-5)
    bad_dl = prod_client.get(f"/api/v1/datasets/download?token={expired_dl}")
    assert bad_dl.status_code == 401

    # Register, create project & model, upload CSV, download signed Parquet, and test sim cap
    prod_client.post(
        "/api/v1/auth/register",
        json={"email": "prod@axiomforge.io", "full_name": "Prod", "password": "Password123!"},
    )
    tok = prod_client.post(
        "/api/v1/auth/login",
        json={"email": "prod@axiomforge.io", "password": "Password123!"},
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {tok}"}

    ws_id = prod_client.get("/api/v1/workspaces", headers=headers).json()[0]["id"]
    proj = prod_client.post(
        f"/api/v1/workspaces/{ws_id}/projects",
        headers=headers,
        json={"name": "Prod Lab", "system_family": "mass_spring_damper"},
    ).json()

    model = prod_client.post(
        f"/api/v1/projects/{proj['id']}/models",
        headers=headers,
        json={"name": "msd_prod", "family": "mass_spring_damper"},
    ).json()

    # Exceeding sim_max_duration_s is cleanly rejected with 422
    too_long = prod_client.post(
        f"/api/v1/models/{model['model_version_id']}/simulate",
        headers=headers,
        json={"excitation": {"kind": "step", "amplitude": 1.0}, "t_span": [0.0, 9999.0]},
    )
    assert too_long.status_code == 422

    csv_body = "time,input,position\n" + "\n".join(f"{i * 0.02},2.0,{0.01 * i}" for i in range(20))
    up = prod_client.post(
        f"/api/v1/projects/{proj['id']}/datasets/upload",
        headers=headers,
        data={"name": "prod_ds"},
        files={"file": ("prod.csv", csv_body.encode("utf-8"), "text/csv")},
    ).json()

    signed_url = prod_client.get(
        f"/api/v1/datasets/{up['dataset_id']}/download-url",
        headers=headers,
    ).json()["signed_url"]
    dl_resp = prod_client.get(signed_url)
    assert dl_resp.status_code == 200
    assert dl_resp.content[:4] == b"PAR1"
