"""Conventional multi-start bounded nonlinear least-squares calibration baseline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from axiomforge_engine.simulation import ExcitationSpec, SimulationError, simulate_model
from axiomforge_engine.specs import ModelSpec


@dataclass(frozen=True)
class LeastSquaresCalibrationResult:
    """Output of conventional bounded nonlinear least-squares calibration."""

    estimated_parameters: dict[str, float]
    residual_rmse: float
    cost: float
    success: bool
    nfev: int


def calibrate_least_squares(
    spec: ModelSpec,
    *,
    excitation: ExcitationSpec,
    y_obs: np.ndarray,
    t_span: tuple[float, float],
    dt: float,
    parameter_names: tuple[str, ...] | None = None,
    n_starts: int = 4,
    seed: int = 42,
) -> LeastSquaresCalibrationResult:
    """Fit selected model parameters by bounded multi-start nonlinear least squares."""
    param_specs = {p.name: p for p in spec.parameters}
    fit_names = parameter_names or tuple(param_specs.keys())
    lower = np.array([param_specs[n].min_value for n in fit_names], dtype=float)
    upper = np.array([param_specs[n].max_value for n in fit_names], dtype=float)
    x_nom = np.array([param_specs[n].nominal for n in fit_names], dtype=float)

    rng = np.random.default_rng(np.random.SeedSequence(seed))
    starts = [x_nom]
    for _ in range(max(0, n_starts - 1)):
        starts.append(rng.uniform(lower, upper))

    def residuals(theta: np.ndarray) -> np.ndarray:
        overrides = {name: float(val) for name, val in zip(fit_names, theta, strict=True)}
        try:
            sim = simulate_model(
                spec,
                excitation=excitation,
                t_span=t_span,
                dt=dt,
                parameter_overrides=overrides,
                seed=seed,
            )
            return np.asarray(sim.position - y_obs, dtype=float)
        except SimulationError:
            return np.full_like(y_obs, 1e4, dtype=float)

    best_res = None
    total_nfev = 0
    for x0 in starts:
        res = least_squares(
            residuals, x0=np.clip(x0, lower, upper), bounds=(lower, upper), max_nfev=80
        )
        total_nfev += int(res.nfev)
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    assert best_res is not None
    est = {name: float(val) for name, val in zip(fit_names, best_res.x, strict=True)}
    rmse = float(np.sqrt(np.mean(best_res.fun**2)))
    return LeastSquaresCalibrationResult(
        estimated_parameters=est,
        residual_rmse=rmse,
        cost=float(best_res.cost),
        success=bool(best_res.success),
        nfev=total_nfev,
    )
