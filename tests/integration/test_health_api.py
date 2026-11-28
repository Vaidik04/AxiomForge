"""Integration smoke tests for the FastAPI health endpoints."""

import pytest
from fastapi.testclient import TestClient

from axiomforge_api.main import app


@pytest.mark.integration
def test_liveness_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "alive", "service": "axiomforge-api"}


@pytest.mark.integration
def test_readiness_endpoint_schema_without_faked_status() -> None:
    client = TestClient(app)
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["service"] == "axiomforge-api"
    assert body["status"] in {"healthy", "degraded"}
    assert isinstance(body["db_ok"], bool)
    assert isinstance(body["redis_ok"], bool)
    assert isinstance(body["storage_ok"], bool)
