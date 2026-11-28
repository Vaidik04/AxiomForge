"""Phase 9 security tests: workspace isolation, RBAC, upload validation, and session expiry."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from axiomforge_api.core.security import create_signed_token
from axiomforge_api.db.models import Base
from axiomforge_api.db.session import get_db
from axiomforge_api.main import app


@pytest.fixture()
def client(tmp_path: Path) -> Generator[TestClient, None, None]:
    db_file = tmp_path / "test_sec.db"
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
def test_cross_workspace_isolation_and_rbac_and_uploads(client: TestClient) -> None:
    # Register two independent users (each gets own workspace)
    r_a = client.post(
        "/api/v1/auth/register",
        json={"email": "alice@example.com", "full_name": "Alice", "password": "Password123!"},
    )
    assert r_a.status_code == 201
    ws_a = r_a.json()["workspace_id"]

    r_b = client.post(
        "/api/v1/auth/register",
        json={"email": "bob@example.com", "full_name": "Bob", "password": "Password123!"},
    )
    assert r_b.status_code == 201

    tok_a = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "Password123!"},
    ).json()["access_token"]
    tok_b = client.post(
        "/api/v1/auth/login",
        json={"email": "bob@example.com", "password": "Password123!"},
    ).json()["access_token"]

    # Bob cannot create project in Alice's workspace
    denied = client.post(
        f"/api/v1/workspaces/{ws_a}/projects",
        headers={"Authorization": f"Bearer {tok_b}"},
        json={"name": "Intrusion", "system_family": "mass_spring_damper"},
    )
    assert denied.status_code == 403

    # Expired session token is rejected with 401
    expired_tok = create_signed_token({"sub": r_a.json()["user_id"]}, ttl_seconds=-10)
    exp_resp = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired_tok}"})
    assert exp_resp.status_code == 401

    # Alice creates project and tests invalid CSV upload (NaN) -> 422
    proj = client.post(
        f"/api/v1/workspaces/{ws_a}/projects",
        headers={"Authorization": f"Bearer {tok_a}"},
        json={"name": "MSD Lab", "system_family": "mass_spring_damper"},
    ).json()

    bad_csv = "time,input,position\n" + "\n".join(
        f"{i * 0.02},1.0,{'nan' if i == 5 else 0.1}" for i in range(15)
    )
    bad_up = client.post(
        f"/api/v1/projects/{proj['id']}/datasets/upload",
        headers={"Authorization": f"Bearer {tok_a}"},
        data={"name": "bad_ds"},
        files={"file": ("bad.csv", bad_csv.encode("utf-8"), "text/csv")},
    )
    assert bad_up.status_code == 422

    # Add Bob as Viewer to Alice's workspace -> Bob still cannot approve repairs (403)
    add_mem = client.post(
        f"/api/v1/workspaces/{ws_a}/members",
        headers={"Authorization": f"Bearer {tok_a}"},
        json={"user_email": "bob@example.com", "role": "Viewer"},
    )
    assert add_mem.status_code == 200
