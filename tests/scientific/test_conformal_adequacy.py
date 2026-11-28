"""Phase 6 scientific acceptance tests for conformal adequacy & open-set rejection."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from axiomforge_engine.adequacy import ConformalAdequacyGate, compute_trajectory_nonconformity
from axiomforge_engine.faults import (
    ErrorClass,
    FaultSpec,
    UnknownMechanismKind,
    simulate_faulted_episode,
)
from axiomforge_engine.simulation import ExcitationSpec, InputKind, SensorConfig, simulate_model
from axiomforge_engine.systems import SystemFamily, get_system_family


@pytest.mark.scientific
def test_conformal_coverage_and_open_set_hysteresis_rejection() -> None:
    fam = SystemFamily.MASS_SPRING_DAMPER
    nom_spec = get_system_family(fam).build_spec()
    exc = ExcitationSpec(kind=InputKind.MULTI_SINE, amplitude=2.5, seed=5)
    noise_std = 0.008

    # 1. Calibrate on 40 independent nominal episodes
    cal_scores: list[float] = []
    nom_pred = simulate_model(nom_spec, excitation=exc, t_span=(0.0, 5.0), dt=0.02, seed=0)
    for s in range(40):
        obs = simulate_model(
            nom_spec,
            excitation=exc,
            t_span=(0.0, 5.0),
            dt=0.02,
            sensor=SensorConfig(noise_std=noise_std),
            seed=100 + s,
        )
        cal_scores.append(
            compute_trajectory_nonconformity(
                obs.measured_position, nom_pred.position, noise_std=noise_std
            )
        )

    gate = ConformalAdequacyGate(np.array(cal_scores), alpha=0.05, cal_amplitude_range=(1.0, 4.0))

    # 2. Check empirical coverage on 30 held-out in-distribution nominal episodes
    in_dist_scores: list[float] = []
    covered = 0
    for s in range(30):
        obs = simulate_model(
            nom_spec,
            excitation=exc,
            t_span=(0.0, 5.0),
            dt=0.02,
            sensor=SensorConfig(noise_std=noise_std),
            seed=500 + s,
        )
        sc = compute_trajectory_nonconformity(
            obs.measured_position, nom_pred.position, noise_std=noise_std
        )
        in_dist_scores.append(sc)
        if not gate.evaluate({"H0": sc}, test_amplitude=2.5).open_set_unknown:
            covered += 1

    coverage = covered / 30.0
    assert coverage >= 0.85

    # 3. Evaluate on 20 unknown-mechanism (hysteresis) episodes -> measure FAR and AUROC
    unknown_scores: list[float] = []
    false_accepted = 0
    for s in range(20):
        unk = simulate_faulted_episode(
            fam,
            FaultSpec(
                fault_id=f"hyst_{s}",
                error_class=ErrorClass.UNKNOWN,
                true_hypothesis_id="H7",
                unknown_mechanism=UnknownMechanismKind.HYSTERESIS,
                unknown_strength=1.5 + 0.05 * s,
            ),
            excitation=exc,
            t_span=(0.0, 5.0),
            dt=0.02,
            default_sensor=SensorConfig(noise_std=noise_std),
            seed=900 + s,
        )
        sc = compute_trajectory_nonconformity(
            unk.result.measured_position, nom_pred.position, noise_std=noise_std
        )
        unknown_scores.append(sc)
        ev = gate.evaluate({"H0": sc}, test_amplitude=2.5)
        if not ev.open_set_unknown:
            false_accepted += 1

    far = false_accepted / 20.0
    y_true = [0] * len(in_dist_scores) + [1] * len(unknown_scores)
    y_score = in_dist_scores + unknown_scores
    auroc = float(roc_auc_score(y_true, y_score))
    assert far <= 0.10
    assert auroc >= 0.95

    # 4. Operating-condition shift triggers exchangeability warning
    shifted = gate.evaluate({"H0": in_dist_scores[0]}, test_amplitude=7.5)
    assert shifted.exchangeability_shift_warning is not None
