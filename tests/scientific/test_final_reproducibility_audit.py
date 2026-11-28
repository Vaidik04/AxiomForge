"""Phase 11 final reproducibility, telemetry, and backup/restore audit tests."""

import importlib.util
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from axiomforge_api.main import app
from axiomforge_engine.discrepancy import analyze_discrepancy
from axiomforge_engine.faults import ErrorClass, FaultSpec, simulate_faulted_episode
from axiomforge_engine.simulation import ExcitationSpec, InputKind, SensorConfig, simulate_model
from axiomforge_engine.systems import SystemFamily, get_system_family


def _load_backup_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "backup_and_restore", Path("scripts/backup_and_restore.py")
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.scientific
def test_final_reproducibility_audit_and_backup_restore(tmp_path: Path) -> None:
    fam = SystemFamily.MASS_SPRING_DAMPER
    nom_spec = get_system_family(fam).build_spec()
    exc = ExcitationSpec(kind=InputKind.STEP, amplitude=2.5)
    fault = FaultSpec(
        fault_id="audit_coulomb",
        error_class=ErrorClass.STRUCTURAL_ERROR,
        true_hypothesis_id="H2",
        include_coulomb_friction=True,
        parameter_overrides={"Fc": 0.65, "vs": 0.05},
    )

    ep1 = simulate_faulted_episode(
        fam,
        fault,
        excitation=exc,
        t_span=(0.0, 4.0),
        dt=0.02,
        default_sensor=SensorConfig(noise_std=0.005),
        seed=42,
    )
    ep2 = simulate_faulted_episode(
        fam,
        fault,
        excitation=exc,
        t_span=(0.0, 4.0),
        dt=0.02,
        default_sensor=SensorConfig(noise_std=0.005),
        seed=42,
    )
    sim_nom = simulate_model(nom_spec, excitation=exc, t_span=(0.0, 4.0), dt=0.02, seed=42)

    d1 = analyze_discrepancy(
        sim_nom.time, ep1.result.measured_position, sim_nom.position, noise_std=0.005
    )
    d2 = analyze_discrepancy(
        sim_nom.time, ep2.result.measured_position, sim_nom.position, noise_std=0.005
    )
    assert d1.model_dump() == d2.model_dump()
    assert ep1.result.provenance.model_sha256 == ep2.result.provenance.model_sha256

    backup_mod = _load_backup_module()
    src_dir = tmp_path / "object_store"
    src_dir.mkdir()
    (src_dir / "traj_001.parquet").write_bytes(b"PAR1_MOCK_BYTES_FOR_CHECKSUM_AUDIT")
    bkp_dir = tmp_path / "backup"
    rst_dir = tmp_path / "restored"
    backup_mod.backup_directory_with_checksums(src_dir, bkp_dir)
    assert backup_mod.restore_and_verify_backup(bkp_dir, rst_dir) is True
    assert (rst_dir / "traj_001.parquet").read_bytes() == b"PAR1_MOCK_BYTES_FOR_CHECKSUM_AUDIT"


@pytest.mark.integration
def test_prometheus_metrics_endpoint() -> None:
    client = TestClient(app)
    client.get("/healthz")
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "axiomforge_api_requests_total" in resp.text
    assert "axiomforge_solver_failures_total" in resp.text
