"""Phase 1 scientific acceptance tests for the physics simulation runtime."""

import math

import numpy as np
import pytest

from axiomforge_engine.simulation import (
    ExcitationSpec,
    InputKind,
    SensorConfig,
    SimulationError,
    StepLimitExceededError,
    simulate_model,
)
from axiomforge_engine.specs import SolverSettings
from axiomforge_engine.systems import SystemFamily, get_system_family


@pytest.mark.scientific
def test_msd_matches_analytical_underdamped_step_response() -> None:
    msd = get_system_family(SystemFamily.MASS_SPRING_DAMPER)
    spec = msd.build_spec()  # m=2.0, c=0.4, k=8.0
    m, c, k = 2.0, 0.4, 8.0
    u0 = 4.0

    res = simulate_model(
        spec,
        excitation=ExcitationSpec(kind=InputKind.STEP, amplitude=u0, t_start=0.0),
        t_span=(0.0, 8.0),
        dt=0.01,
        seed=1,
    )

    omega_n = math.sqrt(k / m)
    zeta = c / (2.0 * math.sqrt(m * k))
    omega_d = omega_n * math.sqrt(1.0 - zeta**2)
    t = res.time
    x_ss = u0 / k
    x_exact = x_ss * (
        1.0
        - np.exp(-zeta * omega_n * t)
        * (np.cos(omega_d * t) + (zeta / math.sqrt(1.0 - zeta**2)) * np.sin(omega_d * t))
    )
    assert np.max(np.abs(res.position - x_exact)) < 1e-5


@pytest.mark.scientific
@pytest.mark.parametrize("family", list(SystemFamily))
def test_all_three_system_families_simulate_cleanly(family: SystemFamily) -> None:
    sys_fam = get_system_family(family)
    spec = sys_fam.build_spec(
        include_coulomb_friction=True,
        include_quadratic_drag=True,
        include_cubic_stiffness=True,
        include_actuator_lag=True,
    )
    res = simulate_model(
        spec,
        excitation=ExcitationSpec(kind=InputKind.CHIRP, amplitude=1.5, duration_s=5.0),
        t_span=(0.0, 5.0),
        dt=0.01,
        seed=7,
    )
    assert len(res.time) == 501
    assert np.all(np.isfinite(res.position))
    assert np.all(np.isfinite(res.model_derived_acceleration))
    assert res.measured_acceleration is None


@pytest.mark.scientific
def test_conservative_energy_consistency_zero_damping_zero_force() -> None:
    msd = get_system_family(SystemFamily.MASS_SPRING_DAMPER)
    spec = msd.build_spec(parameter_overrides={"c": 0.0})
    params = spec.nominal_parameters()
    res = simulate_model(
        spec,
        excitation=ExcitationSpec(kind=InputKind.ZERO),
        t_span=(0.0, 10.0),
        dt=0.01,
        initial_conditions={"x": 0.5, "v": 1.2},
        seed=11,
    )
    energies = np.array(
        [
            msd.conservative_energy(
                {"x": float(res.position[i]), "v": float(res.velocity[i])},
                params,
            )
            for i in range(len(res.time))
        ],
        dtype=float,
    )
    rel_drift = np.max(np.abs(energies - energies[0])) / energies[0]
    assert rel_drift < 1e-5


@pytest.mark.scientific
def test_edge_regimes_extreme_damping_and_varied_dt() -> None:
    msd = get_system_family(SystemFamily.MASS_SPRING_DAMPER)
    spec = msd.build_spec(parameter_overrides={"c": 200.0})
    res_fine = simulate_model(
        spec,
        excitation=ExcitationSpec(kind=InputKind.IMPULSE_PULSE, amplitude=10.0),
        t_span=(0.0, 2.0),
        dt=1e-3,
        seed=3,
    )
    res_coarse = simulate_model(
        spec,
        excitation=ExcitationSpec(kind=InputKind.STEP, amplitude=5.0),
        t_span=(0.0, 10.0),
        dt=0.1,
        seed=3,
    )
    assert np.all(np.isfinite(res_fine.position))
    assert np.all(np.isfinite(res_coarse.position))


@pytest.mark.scientific
def test_determinism_under_fixed_seed_and_sensor_delay() -> None:
    msd = get_system_family(SystemFamily.MASS_SPRING_DAMPER)
    spec = msd.build_spec()
    sensor = SensorConfig(
        scale=1.05, bias=0.02, delay_s=0.04, noise_std=0.01, measure_acceleration=True
    )
    r1 = simulate_model(
        spec,
        excitation=ExcitationSpec(kind=InputKind.PRBS, amplitude=2.0, seed=99),
        t_span=(0.0, 4.0),
        dt=0.01,
        sensor=sensor,
        seed=123,
    )
    r2 = simulate_model(
        spec,
        excitation=ExcitationSpec(kind=InputKind.PRBS, amplitude=2.0, seed=99),
        t_span=(0.0, 4.0),
        dt=0.01,
        sensor=sensor,
        seed=123,
    )
    assert np.array_equal(r1.measured_position, r2.measured_position)
    assert r1.measured_acceleration is not None and r2.measured_acceleration is not None
    assert np.array_equal(r1.measured_acceleration, r2.measured_acceleration)


@pytest.mark.scientific
def test_step_limit_exceeded_raises_scientific_error() -> None:
    msd = get_system_family(SystemFamily.MASS_SPRING_DAMPER)
    spec = msd.build_spec(solver_settings=SolverSettings(max_nfev=100))
    with pytest.raises((StepLimitExceededError, SimulationError)):
        simulate_model(
            spec,
            excitation=ExcitationSpec(
                kind=InputKind.CHIRP, amplitude=20.0, f_end_hz=30.0, duration_s=20.0
            ),
            t_span=(0.0, 20.0),
            dt=0.005,
            seed=1,
        )
