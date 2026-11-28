"""Reproducible regression lab capturing discovered simulation failures."""

from __future__ import annotations

from enum import StrEnum

import numpy as np
from pydantic import BaseModel, ConfigDict

from axiomforge_engine.discrepancy import analyze_discrepancy
from axiomforge_engine.faults import FaultSpec, simulate_faulted_episode
from axiomforge_engine.simulation import ExcitationSpec, SensorConfig, simulate_model
from axiomforge_engine.specs import ModelSpec
from axiomforge_engine.systems import SystemFamily


class RegressionCaseStatus(StrEnum):
    """Lifecycle status of a stored regression case."""

    PENDING = "pending"
    VERIFIED = "verified"
    FAILED = "failed"


class RegressionCase(BaseModel):
    """Immutable specification of a discovered simulation discrepancy regression test."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    family: SystemFamily
    fault: FaultSpec
    excitation: ExcitationSpec
    t_span: tuple[float, float] = (0.0, 4.0)
    dt: float = 0.02
    noise_std: float = 0.005
    seed: int = 42
    expected_discrepancy_on_nominal: bool = True
    max_repaired_rmse: float = 0.05
    status: RegressionCaseStatus = RegressionCaseStatus.PENDING


class RegressionRunResult(BaseModel):
    """Deterministic outcome of executing a single regression case."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    passed: bool
    nominal_discrepancy_detected: bool
    repaired_rmse: float
    new_status: RegressionCaseStatus
    details: str


class RegressionRunner:
    """Executes stored RegressionCases against nominal and repaired models."""

    def run_case(
        self,
        case: RegressionCase,
        *,
        nominal_spec: ModelSpec,
        repaired_spec: ModelSpec,
    ) -> RegressionRunResult:
        ep = simulate_faulted_episode(
            case.family,
            case.fault,
            excitation=case.excitation,
            t_span=case.t_span,
            dt=case.dt,
            default_sensor=SensorConfig(noise_std=case.noise_std),
            seed=case.seed,
            experiment_id=case.case_id,
        )
        sim_nom = simulate_model(
            nominal_spec,
            excitation=case.excitation,
            t_span=case.t_span,
            dt=case.dt,
            seed=case.seed,
        )
        disc = analyze_discrepancy(
            sim_nom.time,
            ep.result.measured_position,
            sim_nom.position,
            noise_std=case.noise_std,
        )
        sim_rep = simulate_model(
            repaired_spec,
            excitation=case.excitation,
            t_span=case.t_span,
            dt=case.dt,
            seed=case.seed,
        )
        rep_rmse = float(np.sqrt(np.mean((sim_rep.position - ep.result.measured_position) ** 2)))

        passed = (
            disc.discrepancy_detected == case.expected_discrepancy_on_nominal
            and rep_rmse <= case.max_repaired_rmse
        )
        status = RegressionCaseStatus.VERIFIED if passed else RegressionCaseStatus.FAILED
        return RegressionRunResult(
            case_id=case.case_id,
            passed=passed,
            nominal_discrepancy_detected=disc.discrepancy_detected,
            repaired_rmse=rep_rmse,
            new_status=status,
            details=(
                f"nominal_discrepancy={disc.discrepancy_detected}, "
                f"repaired_rmse={rep_rmse:.5f} (limit={case.max_repaired_rmse:.5f})"
            ),
        )

    def run_suite(
        self,
        cases: list[RegressionCase],
        *,
        nominal_spec: ModelSpec,
        repaired_spec: ModelSpec,
    ) -> list[RegressionRunResult]:
        return [
            self.run_case(c, nominal_spec=nominal_spec, repaired_spec=repaired_spec) for c in cases
        ]
