"""Phase 7 scientific acceptance tests for model repair, approval gates, and regression lab."""

import pytest

from axiomforge_engine.faults import ErrorClass, FaultSpec, simulate_faulted_episode
from axiomforge_engine.inference import CausalConfidence, EpisodeObservation
from axiomforge_engine.repair import (
    ApprovalStatus,
    RegressionCase,
    RegressionCaseStatus,
    RegressionRunner,
    build_repair_proposal,
    validate_repair_proposal,
)
from axiomforge_engine.simulation import ExcitationSpec, InputKind, SensorConfig
from axiomforge_engine.systems import SystemFamily, get_system_family


@pytest.mark.scientific
def test_repair_proposal_validation_approval_gate_and_regression_determinism() -> None:
    fam = SystemFamily.MASS_SPRING_DAMPER
    sys_fam = get_system_family(fam)
    original_spec = sys_fam.build_spec()
    repaired_spec = sys_fam.build_spec(
        include_coulomb_friction=True,
        parameter_overrides={"Fc": 0.75, "vs": 0.05},
        model_id="msd_repaired_v2",
        version="2.0.0",
    )

    proposal = build_repair_proposal(
        "prop_001",
        original_spec=original_spec,
        repaired_spec=repaired_spec,
        hypothesis_id="H2",
        causal_confidence=CausalConfidence.EXPERIMENTALLY_VERIFIED_CAUSE,
    )
    assert proposal.requires_human_approval is True
    assert proposal.certified_for_safety_critical_control is False
    assert proposal.approval_status == ApprovalStatus.PENDING_REVIEW
    assert "Fc" in proposal.parameter_changes

    fault = FaultSpec(
        fault_id="coulomb_reg",
        error_class=ErrorClass.STRUCTURAL_ERROR,
        true_hypothesis_id="H2",
        include_coulomb_friction=True,
        parameter_overrides={"Fc": 0.75, "vs": 0.05},
    )
    unseen_exc = ExcitationSpec(kind=InputKind.CHIRP, amplitude=3.0, f_end_hz=3.0, duration_s=5.0)
    ep = simulate_faulted_episode(
        fam,
        fault,
        excitation=unseen_exc,
        t_span=(0.0, 5.0),
        dt=0.02,
        default_sensor=SensorConfig(noise_std=0.005),
        seed=77,
    )
    held_out = [
        EpisodeObservation(
            excitation=unseen_exc,
            time=ep.result.time,
            y_obs=ep.result.measured_position,
            t_span=(0.0, 5.0),
            dt=0.02,
            noise_std_hint=0.005,
        )
    ]

    val_pending = validate_repair_proposal(original_spec, proposal, held_out, seed=77)
    assert val_pending.repaired_beats_original is True
    assert val_pending.ready_for_promotion is False  # Blocked without human approval

    approved = proposal.approve("reviewer_alice", "Verified on unseen chirp.")
    val_approved = validate_repair_proposal(original_spec, approved, held_out, seed=77)
    assert val_approved.ready_for_promotion is True

    # Regression runner determinism
    case = RegressionCase(
        case_id="reg_001",
        family=fam,
        fault=fault,
        excitation=unseen_exc,
        t_span=(0.0, 5.0),
        dt=0.02,
        noise_std=0.005,
        seed=77,
    )
    runner = RegressionRunner()
    res1 = runner.run_case(case, nominal_spec=original_spec, repaired_spec=repaired_spec)
    res2 = runner.run_case(case, nominal_spec=original_spec, repaired_spec=repaired_spec)
    assert res1.passed is True
    assert res1.new_status == RegressionCaseStatus.VERIFIED
    assert res1.repaired_rmse == res2.repaired_rmse
