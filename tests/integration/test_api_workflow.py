"""Phase 9 end-to-end backend API workflow integration test."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from axiomforge_api.db.models import Base
from axiomforge_api.db.session import get_db
from axiomforge_api.main import app
from axiomforge_engine.faults import ErrorClass, FaultSpec, simulate_faulted_episode
from axiomforge_engine.simulation import ExcitationSpec, InputKind, SensorConfig
from axiomforge_engine.systems import SystemFamily


@pytest.fixture()
def api_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    db_file = tmp_path / "test_api.db"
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


@pytest.mark.integration
def test_full_backend_investigation_and_idempotency_and_approval(api_client: TestClient) -> None:
    reg = api_client.post(
        "/api/v1/auth/register",
        json={"email": "lead@axiomforge.io", "full_name": "Lead", "password": "Password123!"},
    )
    assert reg.status_code == 201
    ws_id = reg.json()["workspace_id"]
    tok = api_client.post(
        "/api/v1/auth/login",
        json={"email": "lead@axiomforge.io", "password": "Password123!"},
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {tok}"}

    proj = api_client.post(
        f"/api/v1/workspaces/{ws_id}/projects",
        headers=headers,
        json={"name": "MSD Investigation", "system_family": "mass_spring_damper"},
    ).json()

    model = api_client.post(
        f"/api/v1/projects/{proj['id']}/models",
        headers=headers,
        json={"name": "msd_nom", "family": "mass_spring_damper"},
    ).json()

    # Simulate reference Coulomb friction trajectory and upload as CSV
    exc = ExcitationSpec(kind=InputKind.STEP, amplitude=2.5)
    ep = simulate_faulted_episode(
        SystemFamily.MASS_SPRING_DAMPER,
        FaultSpec(
            fault_id="coulomb_api",
            error_class=ErrorClass.STRUCTURAL_ERROR,
            true_hypothesis_id="H2",
            include_coulomb_friction=True,
            parameter_overrides={"Fc": 0.7, "vs": 0.05},
        ),
        excitation=exc,
        t_span=(0.0, 4.0),
        dt=0.02,
        default_sensor=SensorConfig(noise_std=0.005),
        seed=42,
    )
    csv_lines = ["time,input,position\n"] + [
        f"{t},{u},{y}\n"
        for t, u, y in zip(
            ep.result.time, ep.result.input_force, ep.result.measured_position, strict=True
        )
    ]
    ds = api_client.post(
        f"/api/v1/projects/{proj['id']}/datasets/upload",
        headers=headers,
        data={"name": "obs_step"},
        files={"file": ("obs.csv", "".join(csv_lines).encode("utf-8"), "text/csv")},
    ).json()

    # Traceable derived dataset
    derived = api_client.post(
        f"/api/v1/datasets/{ds['dataset_id']}/derive",
        headers=headers,
        json={"name": "obs_step_detrended", "detrend_bias": True},
    )
    assert derived.status_code == 201
    assert "detrend_initial_bias" in derived.json()["preprocessing_history"]

    # Idempotent diagnosis start
    diag_req = {
        "model_version_id": model["model_version_id"],
        "dataset_id": ds["dataset_id"],
        "excitation": exc.model_dump(mode="json"),
        "seed": 42,
    }
    d1 = api_client.post(
        f"/api/v1/projects/{proj['id']}/diagnoses/start",
        headers={**headers, "Idempotency-Key": "idem-001"},
        json=diag_req,
    )
    assert d1.status_code == 202
    assert d1.json()["idempotent_replay"] is False

    d2 = api_client.post(
        f"/api/v1/projects/{proj['id']}/diagnoses/start",
        headers={**headers, "Idempotency-Key": "idem-001"},
        json=diag_req,
    )
    assert d2.status_code == 202
    assert d2.json()["idempotent_replay"] is True
    assert d2.json()["job_id"] == d1.json()["job_id"]

    diag_id = d1.json()["result"]["diagnosis_id"]
    rep = api_client.post(
        f"/api/v1/diagnoses/{diag_id}/repairs",
        headers=headers,
        json={"hypothesis_code": "H2", "parameter_overrides": {"Fc": 0.7}},
    )
    assert rep.status_code == 201
    assert rep.json()["approval_status"] == "pending_review"

    approved = api_client.post(
        f"/api/v1/repairs/{rep.json()['repair_id']}/review",
        headers=headers,
        json={"approve": True, "note": "Reviewed by Owner"},
    )
    assert approved.status_code == 200
    assert approved.json()["approval_status"] == "approved"
