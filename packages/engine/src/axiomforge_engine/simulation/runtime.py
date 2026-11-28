"""Deterministic ODE simulation runtime built on SciPy solve_ivp."""

from __future__ import annotations

import json
import time as perf_time
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from axiomforge_engine.provenance import RunProvenance, canonical_sha256
from axiomforge_engine.simulation.inputs import ExcitationSpec, build_input_function
from axiomforge_engine.simulation.sensor import SensorConfig, apply_sensor_model
from axiomforge_engine.specs.model_spec import ModelSpec
from axiomforge_engine.systems import get_system_family


class SimulationError(RuntimeError):
    """Base error for scientific simulation failures."""


class SolverDivergenceError(SimulationError):
    """Raised when the ODE integrator fails to converge or returns an error status."""


class StepLimitExceededError(SimulationError):
    """Raised when RHS function evaluations exceed the configured cap."""


class NonFiniteStateError(SimulationError):
    """Raised when simulated states become NaN or Inf."""


@dataclass(frozen=True)
class SimulationResult:
    """Structured simulation trajectory with distinct derived vs measured channels."""

    time: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    model_derived_acceleration: np.ndarray
    measured_position: np.ndarray
    measured_velocity: np.ndarray
    measured_acceleration: np.ndarray | None
    input_force: np.ndarray
    states: dict[str, np.ndarray]
    model_id: str
    parameter_config: dict[str, float]
    experiment_id: str
    provenance: RunProvenance


def simulate_model(
    spec: ModelSpec,
    *,
    excitation: ExcitationSpec,
    t_span: tuple[float, float] = (0.0, 10.0),
    dt: float = 0.01,
    initial_conditions: Mapping[str, float] | None = None,
    parameter_overrides: Mapping[str, float] | None = None,
    sensor: SensorConfig | None = None,
    seed: int = 42,
    experiment_id: str = "exp_001",
) -> SimulationResult:
    """Simulate a declarative ModelSpec deterministically using SciPy solve_ivp."""
    if t_span[1] <= t_span[0]:
        raise SimulationError(f"Invalid t_span {t_span}: t_end must exceed t_start.")
    if dt <= 0.0:
        raise SimulationError(f"Invalid sampling step dt={dt}: must be positive.")

    system = get_system_family(spec.family)
    compiled_eqs = spec.compile_state_equations()
    state_names = [s.name for s in spec.states]
    params = spec.nominal_parameters()
    if parameter_overrides:
        for k, v in parameter_overrides.items():
            if k not in params:
                raise SimulationError(
                    f"Unknown parameter override '{k}' for model '{spec.model_id}'."
                )
            params[k] = float(v)

    ics = spec.default_initial_conditions()
    if initial_conditions:
        for k, v in initial_conditions.items():
            if k not in ics:
                raise SimulationError(
                    f"Unknown initial condition '{k}' for model '{spec.model_id}'."
                )
            ics[k] = float(v)

    y0 = np.array([ics[name] for name in state_names], dtype=float)
    u_fn = build_input_function(excitation)

    n_eval = 0
    max_nfev = spec.solver_settings.max_nfev
    wall_start = perf_time.monotonic()
    wall_limit = spec.solver_settings.wall_timeout_s

    env: dict[str, float] = dict(params)
    primary_in = system.primary_input_name
    compiled_list = tuple(compiled_eqs[sname] for sname in state_names)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        nonlocal n_eval
        n_eval += 1
        if n_eval > max_nfev:
            raise StepLimitExceededError(
                f"ODE RHS evaluation limit ({max_nfev}) exceeded for model '{spec.model_id}'."
            )
        if perf_time.monotonic() - wall_start > wall_limit:
            raise StepLimitExceededError(
                f"Simulation wall-time limit ({wall_limit}s) exceeded for model '{spec.model_id}'."
            )
        if not np.all(np.isfinite(y)):
            raise NonFiniteStateError(
                f"Non-finite state encountered at t={t:.4f}s in model '{spec.model_id}'."
            )

        env["t"] = float(t)
        env[primary_in] = float(u_fn(float(t)))
        for idx, sname in enumerate(state_names):
            env[sname] = float(y[idx])

        dy = np.empty(len(state_names), dtype=float)
        for idx, eq_fn in enumerate(compiled_list):
            val = float(eq_fn.evaluate(env))
            if not np.isfinite(val):
                raise NonFiniteStateError(
                    f"Non-finite derivative for state '{state_names[idx]}' at t={t:.4f}s."
                )
            dy[idx] = val
        return dy

    t_eval = np.arange(t_span[0], t_span[1] + 0.5 * dt, dt, dtype=float)
    t_eval = np.clip(t_eval[t_eval <= t_span[1] + 1e-12], t_span[0], t_span[1])

    solve_kwargs: dict[str, object] = {
        "method": spec.solver_settings.method,
        "t_eval": t_eval,
        "rtol": spec.solver_settings.rtol,
        "atol": spec.solver_settings.atol,
        "dense_output": True,
    }
    if spec.solver_settings.max_step is not None:
        solve_kwargs["max_step"] = spec.solver_settings.max_step

    sol = solve_ivp(rhs, t_span, y0, **solve_kwargs)
    if not sol.success or sol.sol is None:
        raise SolverDivergenceError(
            f"Solver '{spec.solver_settings.method}' failed for '{spec.model_id}': {sol.message}"
        )

    if not np.all(np.isfinite(sol.y)):
        raise NonFiniteStateError(
            f"Solver output contains non-finite values for '{spec.model_id}'."
        )

    states_dict = {name: sol.y[idx].copy() for idx, name in enumerate(state_names)}
    input_arr = np.array([float(u_fn(float(t))) for t in sol.t], dtype=float)

    derived_acc = np.empty_like(sol.t)
    for k_idx in range(len(sol.t)):
        st_k = {name: float(sol.y[s_idx, k_idx]) for s_idx, name in enumerate(state_names)}
        derived_acc[k_idx] = system.derived_acceleration(st_k, float(input_arr[k_idx]), params)

    pos_idx = state_names.index(system.primary_position_state)
    vel_idx = state_names.index(system.primary_velocity_state)

    sensor_cfg = sensor or SensorConfig()
    meas_pos, meas_vel, meas_acc = apply_sensor_model(
        time=sol.t,
        t0=t_span[0],
        dense_eval=sol.sol,
        pos_idx=pos_idx,
        vel_idx=vel_idx,
        derived_accel=derived_acc,
        sensor=sensor_cfg,
        seed=seed,
    )

    cfg_payload = json.dumps(
        {
            "excitation": excitation.model_dump(mode="json"),
            "parameter_config": params,
            "initial_conditions": ics,
            "sensor": sensor_cfg.model_dump(mode="json"),
            "t_span": list(t_span),
            "dt": dt,
        },
        sort_keys=True,
        separators=(",", ":"),
    )

    provenance = RunProvenance(
        seed=seed,
        model_id=spec.model_id,
        model_version=spec.version,
        model_sha256=spec.model_sha256(),
        config_sha256=canonical_sha256(cfg_payload),
        solver_settings={
            **spec.solver_settings.model_dump(mode="json"),
            "nfev": int(sol.nfev),
        },
    )

    return SimulationResult(
        time=sol.t.copy(),
        position=sol.y[pos_idx].copy(),
        velocity=sol.y[vel_idx].copy(),
        model_derived_acceleration=derived_acc,
        measured_position=meas_pos,
        measured_velocity=meas_vel,
        measured_acceleration=meas_acc,
        input_force=input_arr,
        states=states_dict,
        model_id=spec.model_id,
        parameter_config=params,
        experiment_id=experiment_id,
        provenance=provenance,
    )
