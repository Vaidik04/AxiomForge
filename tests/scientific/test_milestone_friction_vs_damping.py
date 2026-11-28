"""FIRST MAJOR MILESTONE: Friction-vs-Damping active diagnostic investigation."""

import numpy as np
import pytest

from axiomforge_engine.experiments import (
    CandidateExperiment,
    SelectionStrategy,
    build_candidate_catalogue,
    run_active_investigation,
)
from axiomforge_engine.faults import ErrorClass, FaultSpec, simulate_faulted_episode
from axiomforge_engine.hypotheses import build_hypothesis_library
from axiomforge_engine.inference import CausalConfidence, EpisodeObservation
from axiomforge_engine.simulation import ExcitationSpec, InputKind, SensorConfig, simulate_model
from axiomforge_engine.systems import SystemFamily, get_system_family


@pytest.mark.scientific
def test_milestone_friction_versus_damping_active_resolution() -> None:
    """Run independent friction-vs-damping cases and report honest active-diagnosis success rate."""
    fam = SystemFamily.MASS_SPRING_DAMPER
    lib = [h for h in build_hypothesis_library(fam) if h.hypothesis_id in {"H0", "H1", "H2", "H3"}]
    candidates = build_candidate_catalogue(fam)
    initial_exc = ExcitationSpec(kind=InputKind.SINE, amplitude=2.2, frequency_hz=1.0)
    unseen_exc = ExcitationSpec(kind=InputKind.CHIRP, amplitude=2.8, f_end_hz=3.0, duration_s=5.0)
    noise_std = 0.008

    n_cases = 5
    correct_active = 0
    repaired_beats_nominal = 0

    for idx in range(n_cases):
        seed = 500 + idx * 13
        fc_true = 0.55 + 0.08 * idx
        fault = FaultSpec(
            fault_id=f"coulomb_{idx}",
            error_class=ErrorClass.STRUCTURAL_ERROR,
            true_hypothesis_id="H2",
            include_coulomb_friction=True,
            parameter_overrides={"Fc": fc_true, "vs": 0.05},
        )
        ep_init = simulate_faulted_episode(
            fam,
            fault,
            excitation=initial_exc,
            t_span=(0.0, 4.0),
            dt=0.02,
            default_sensor=SensorConfig(noise_std=noise_std),
            seed=seed,
        )
        init_obs = [
            EpisodeObservation(
                excitation=initial_exc,
                time=ep_init.result.time,
                y_obs=ep_init.result.measured_position,
                t_span=(0.0, 4.0),
                dt=0.02,
                noise_std_hint=noise_std,
            )
        ]

        def oracle(cand: CandidateExperiment, exp_seed: int, f: FaultSpec = fault):  # type: ignore[no-untyped-def]
            return simulate_faulted_episode(
                fam,
                f,
                excitation=cand.excitation,
                t_span=cand.t_span,
                dt=cand.dt,
                initial_conditions=cand.initial_conditions,
                default_sensor=SensorConfig(noise_std=noise_std),
                seed=exp_seed,
                experiment_id=cand.experiment_id,
            ).result

        res = run_active_investigation(
            fam,
            init_obs,
            candidates,
            oracle,
            strategy=SelectionStrategy.CADI_RISK_REDUCTION,
            hypotheses=lib,
            max_experiments=2,
            total_budget=4.0,
            confidence_threshold=0.75,
            min_bayes_factor=3.0,
            noise_std=noise_std,
            seed=seed,
        )

        if res.final_diagnosis.top_hypothesis_id == "H2":
            correct_active += 1
            if len(res.steps) > 1:
                assert (
                    res.final_diagnosis.causal_confidence
                    == CausalConfidence.EXPERIMENTALLY_VERIFIED_CAUSE
                )

            # Validate repaired model against nominal on unseen chirp trajectory
            h2_post = next(
                r for r in res.final_diagnosis.ranked_hypotheses if r.hypothesis_id == "H2"
            )
            repaired_spec = get_system_family(fam).build_spec(
                include_coulomb_friction=True,
                parameter_overrides=h2_post.mle_fit.theta_hat,
            )
            nominal_spec = get_system_family(fam).build_spec()
            truth_unseen = simulate_faulted_episode(
                fam,
                fault,
                excitation=unseen_exc,
                t_span=(0.0, 5.0),
                dt=0.02,
                default_sensor=SensorConfig(noise_std=noise_std),
                seed=seed + 999,
            )
            pred_rep = simulate_model(
                repaired_spec, excitation=unseen_exc, t_span=(0.0, 5.0), dt=0.02, seed=1
            )
            pred_nom = simulate_model(
                nominal_spec, excitation=unseen_exc, t_span=(0.0, 5.0), dt=0.02, seed=1
            )
            rmse_rep = float(
                np.sqrt(np.mean((pred_rep.position - truth_unseen.result.measured_position) ** 2))
            )
            rmse_nom = float(
                np.sqrt(np.mean((pred_nom.position - truth_unseen.result.measured_position) ** 2))
            )
            if rmse_rep < rmse_nom:
                repaired_beats_nominal += 1

    success_rate = correct_active / n_cases
    assert success_rate >= 0.80, f"Milestone active-diagnosis success rate: {success_rate:.2f}"
    assert repaired_beats_nominal == correct_active
