"""Phase 0 smoke tests for engine, eval, and backend packages."""

import pytest

from axiomforge_api import __version__ as api_version
from axiomforge_engine import RunProvenance, get_runtime_versions
from axiomforge_engine import __version__ as engine_version
from axiomforge_eval import __version__ as eval_version


@pytest.mark.unit
def test_package_versions_are_defined() -> None:
    assert engine_version == "0.1.0"
    assert eval_version == "0.1.0"
    assert api_version == "0.1.0"


@pytest.mark.unit
def test_runtime_versions_and_provenance_record() -> None:
    versions = get_runtime_versions()
    assert "python" in versions
    assert "numpy" in versions
    assert "scipy" in versions

    prov = RunProvenance(
        seed=42,
        model_id="msd_nominal",
        model_version="0.1.0",
        model_sha256="0" * 64,
        config_sha256="1" * 64,
        solver_settings={"method": "RK45", "rtol": 1e-7, "atol": 1e-9},
    )
    assert prov.seed == 42
    assert prov.library_versions["python"] == versions["python"]
