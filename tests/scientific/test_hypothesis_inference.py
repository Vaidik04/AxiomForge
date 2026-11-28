"""Phase 4 scientific acceptance tests for hypothesis engine, Bayesian inference & CADI."""

import numpy as np
import pytest

from axiomforge_engine.faults import ErrorClass, FaultSpec, simulate_faulted_episode
from axiomforge_engine.hypotheses import build_hypothesis_library
from axiomforge_engine.inference import (
    CausalConfidence,
    DiagnosticStatus,
    EpisodeObservation,
    fit_hypothesis_mle,
    run_bayesian_inference,
    run_cadi_diagnosis,
)
from axiomforge_engine.simulation import ExcitationSpec, InputKind, SensorConfig
from axiomforge_engine.systems import SystemFamily


@pytest.mark.scientific
def test_hypothesis_library_validates_for_all_families() -> None:
    for fam in SystemFamily:
        lib = build_hypothesis_library(fam)
        ids = [h.hypothesis_id for h in lib]
        assert ids == ["H0", "H1", "H2", "H3", "H4", "H5", "H6", "H7"]


@pytest.mark.scientific
def test_bayesian_parameter_recovery_and_interval_coverage() -> None:
    fam = SystemFamily.MASS_SPRING_DAMPER
    lib = build_hypothesis_library(fam)
    h1 = next(h for h in lib if h.hypothesis_id == "H1")
    excitation = ExcitationSpec(kind=InputKind.MULTI_SINE, amplitude=3.0, seed=11)

    true_c, true_k = 1.15, 9.2
    covered = 0
    n_trials = 5
    for s in range(n_trials):
        ep = simulate_faulted_episode(
            fam,
            FaultSpec(
                fault_id="param_recovery",
                error_class=ErrorClass.PARAMETER_ERROR,
                true_hypothesis_id="H1",
                parameter_overrides={"c": true_c, "k": true_k},
            ),
            excitation=excitation,
            t_span=(0.0, 5.0),
            dt=0.02,
            default_sensor=SensorConfig(noise_std=0.008),
            seed=200 + s,
        )
        obs = [
            EpisodeObservation(
                excitation=excitation,
                time=ep.result.time,
                y_obs=ep.result.measured_position,
                t_span=(0.0, 5.0),
                dt=0.02,
                noise_std_hint=0.008,
            )
        ]
        mle = fit_hypothesis_mle(h1, obs, n_starts=3, seed=200 + s)
        bayes = run_bayesian_inference(h1, obs, mle, n_chains=3, n_draws=120, n_warmup=60, seed=s)
        assert abs(bayes.posterior_mean["c"] - true_c) < 0.1
        assert abs(bayes.posterior_mean["k"] - true_k) < 0.25
        lo_c, hi_c = bayes.ci_95["c"]
        if lo_c <= true_c <= hi_c:
            covered += 1

    assert covered >= 3  # Majority of 95% intervals cover true parameter


@pytest.mark.scientific
def test_cadi_identifies_coulomb_friction_on_rich_chirp_and_marks_plausible() -> None:
    fam = SystemFamily.MASS_SPRING_DAMPER
    excitation = ExcitationSpec(kind=InputKind.CHIRP, amplitude=3.5, f_end_hz=3.5, duration_s=6.0)
    ep = simulate_faulted_episode(
        fam,
        FaultSpec(
            fault_id="coulomb",
            error_class=ErrorClass.STRUCTURAL_ERROR,
            true_hypothesis_id="H2",
            include_coulomb_friction=True,
            parameter_overrides={"Fc": 0.9, "vs": 0.05},
        ),
        excitation=excitation,
        t_span=(0.0, 6.0),
        dt=0.02,
        default_sensor=SensorConfig(noise_std=0.005),
        seed=42,
    )
    obs = [
        EpisodeObservation(
            excitation=excitation,
            time=ep.result.time,
            y_obs=ep.result.measured_position,
            t_span=(0.0, 6.0),
            dt=0.02,
            noise_std_hint=0.005,
        )
    ]
    diag = run_cadi_diagnosis(fam, obs, seed=42)
    assert diag.top_hypothesis_id == "H2"
    assert diag.status == DiagnosticStatus.IDENTIFIED
    assert diag.causal_confidence == CausalConfidence.PLAUSIBLE_EXPLANATION


@pytest.mark.scientific
def test_cadi_flags_ambiguous_when_friction_and_damping_confounded() -> None:
    fam = SystemFamily.MASS_SPRING_DAMPER
    # Single-frequency moderate sine often confounds viscous damping vs friction/drag
    excitation = ExcitationSpec(kind=InputKind.SINE, amplitude=2.2, frequency_hz=1.0)
    ep = simulate_faulted_episode(
        fam,
        FaultSpec(
            fault_id="weak_coulomb",
            error_class=ErrorClass.STRUCTURAL_ERROR,
            true_hypothesis_id="H2",
            include_coulomb_friction=True,
            parameter_overrides={"Fc": 0.25, "vs": 0.05},
        ),
        excitation=excitation,
        t_span=(0.0, 4.0),
        dt=0.02,
        default_sensor=SensorConfig(noise_std=0.015),
        seed=9,
    )
    obs = [
        EpisodeObservation(
            excitation=excitation,
            time=ep.result.time,
            y_obs=ep.result.measured_position,
            t_span=(0.0, 4.0),
            dt=0.02,
            noise_std_hint=0.015,
        )
    ]
    diag = run_cadi_diagnosis(fam, obs, seed=9, confidence_threshold=0.92, min_bayes_factor=8.0)
    assert diag.status == DiagnosticStatus.AMBIGUOUS
    assert len(diag.ambiguous_hypotheses) >= 1
    assert np.isclose(sum(r.posterior_probability for r in diag.ranked_hypotheses), 1.0, atol=1e-6)
