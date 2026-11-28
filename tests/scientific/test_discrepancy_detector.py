"""Phase 3 scientific acceptance tests for discrepancy detection and LS baseline."""

import pytest

from axiomforge_engine.discrepancy import (
    DiscrepancyReport,
    analyze_discrepancy,
    calibrate_least_squares,
)
from axiomforge_engine.faults import ErrorClass, FaultSpec, simulate_faulted_episode
from axiomforge_engine.simulation import ExcitationSpec, InputKind, SensorConfig, simulate_model
from axiomforge_engine.systems import SystemFamily, get_system_family


@pytest.mark.scientific
def test_discrepancy_report_never_announces_cause() -> None:
    fields = set(DiscrepancyReport.model_fields.keys())
    forbidden = {"cause", "hypothesis", "fault_class", "error_class", "diagnosis"}
    assert not fields.intersection(forbidden)


@pytest.mark.scientific
def test_detects_injected_fault_onset_and_controls_false_alarm_rate() -> None:
    msd = get_system_family(SystemFamily.MASS_SPRING_DAMPER)
    nominal_spec = msd.build_spec()
    excitation = ExcitationSpec(kind=InputKind.STEP, amplitude=3.0, t_start=1.0)

    # 1. Fault-free false-alarm rate across 40 independent seeds
    noise_std = 0.01
    nom_sim = simulate_model(
        nominal_spec,
        excitation=excitation,
        t_span=(0.0, 6.0),
        dt=0.02,
        seed=0,
    )
    false_alarms = 0
    n_trials = 40
    for s in range(n_trials):
        obs_sim = simulate_model(
            nominal_spec,
            excitation=excitation,
            t_span=(0.0, 6.0),
            dt=0.02,
            sensor=SensorConfig(noise_std=noise_std),
            seed=1000 + s,
        )
        rep = analyze_discrepancy(
            nom_sim.time,
            obs_sim.measured_position,
            nom_sim.position,
            noise_std=noise_std,
        )
        if rep.discrepancy_detected:
            false_alarms += 1
    far = false_alarms / n_trials
    assert far <= 0.10, f"False-alarm rate too high: {far:.3f}"

    # 2. Injected Coulomb friction fault after t_start=1.0s
    faulted = simulate_faulted_episode(
        SystemFamily.MASS_SPRING_DAMPER,
        FaultSpec(
            fault_id="coulomb_test",
            error_class=ErrorClass.STRUCTURAL_ERROR,
            true_hypothesis_id="H2",
            include_coulomb_friction=True,
            parameter_overrides={"Fc": 0.9, "vs": 0.05},
        ),
        excitation=excitation,
        t_span=(0.0, 6.0),
        dt=0.02,
        default_sensor=SensorConfig(noise_std=noise_std),
        seed=42,
    )
    rep_fault = analyze_discrepancy(
        nom_sim.time,
        faulted.result.measured_position,
        nom_sim.position,
        noise_std=noise_std,
    )
    assert rep_fault.discrepancy_detected
    assert rep_fault.onset_time_s is not None
    assert rep_fault.onset_time_s >= 1.0


@pytest.mark.scientific
def test_least_squares_recovers_parameter_fault() -> None:
    msd = get_system_family(SystemFamily.MASS_SPRING_DAMPER)
    nominal_spec = msd.build_spec()
    excitation = ExcitationSpec(kind=InputKind.MULTI_SINE, amplitude=3.0, seed=7)
    faulted = simulate_faulted_episode(
        SystemFamily.MASS_SPRING_DAMPER,
        FaultSpec(
            fault_id="param_c",
            error_class=ErrorClass.PARAMETER_ERROR,
            true_hypothesis_id="H1",
            parameter_overrides={"c": 1.35},
        ),
        excitation=excitation,
        t_span=(0.0, 6.0),
        dt=0.02,
        default_sensor=SensorConfig(noise_std=0.002),
        seed=7,
    )
    ls = calibrate_least_squares(
        nominal_spec,
        excitation=excitation,
        y_obs=faulted.result.measured_position,
        t_span=(0.0, 6.0),
        dt=0.02,
        parameter_names=("c",),
        n_starts=3,
        seed=7,
    )
    assert ls.success
    assert abs(ls.estimated_parameters["c"] - 1.35) < 0.05
