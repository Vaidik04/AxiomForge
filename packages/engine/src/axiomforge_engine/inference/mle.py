"""Multi-start bounded MLE parameter and observation inference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy.optimize import least_squares

from axiomforge_engine.hypotheses import HypothesisSpec
from axiomforge_engine.simulation import (
    ExcitationSpec,
    SensorConfig,
    SimulationError,
    simulate_model,
)


class EpisodeObservation(BaseModel):
    """Observed trajectory for inference."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    excitation: ExcitationSpec
    time: np.ndarray
    y_obs: np.ndarray
    t_span: tuple[float, float]
    dt: float
    initial_conditions: dict[str, float] | None = None
    noise_std_hint: float = 0.01


@dataclass(frozen=True)
class HypothesisMLEFit:
    """Bounded multi-start MLE result for one candidate hypothesis."""

    hypothesis_id: str
    param_names: tuple[str, ...]
    theta_hat: dict[str, float]
    phi_hat: dict[str, float]
    noise_sigma_hat: float
    log_likelihood: float
    aic: float
    bic: float
    jacobian: np.ndarray
    cov_approx: np.ndarray
    converged: bool
    nfev: int
    warnings: tuple[str, ...]


def evaluate_hypothesis_predictions(
    hypothesis: HypothesisSpec,
    observations: list[EpisodeObservation],
    param_vector: np.ndarray,
    *,
    seed: int = 42,
) -> np.ndarray:
    """Simulate concatenated predicted outputs across observations for a parameter vector."""
    assert hypothesis.model_spec is not None
    all_names = hypothesis.free_physical_params + hypothesis.free_sensor_params
    vals = {name: float(val) for name, val in zip(all_names, param_vector, strict=True)}
    phys_ov = {k: vals[k] for k in hypothesis.free_physical_params}
    sensor_cfg = SensorConfig(
        scale=vals.get("scale", 1.0),
        bias=vals.get("bias", 0.0),
        delay_s=vals.get("delay_s", 0.0),
        noise_std=0.0,
    )

    preds: list[np.ndarray] = []
    for obs in observations:
        sim = simulate_model(
            hypothesis.model_spec,
            excitation=obs.excitation,
            t_span=obs.t_span,
            dt=obs.dt,
            initial_conditions=obs.initial_conditions,
            parameter_overrides=phys_ov,
            sensor=sensor_cfg,
            seed=seed,
        )
        preds.append(sim.measured_position)
    return np.concatenate(preds)


def fit_hypothesis_mle(
    hypothesis: HypothesisSpec,
    observations: list[EpisodeObservation],
    *,
    n_starts: int = 4,
    seed: int = 42,
) -> HypothesisMLEFit:
    """Fit physical + observation parameters via multi-start bounded MLE."""
    if hypothesis.model_spec is None:
        raise ValueError("Cannot run MLE on fallback hypothesis H7.")

    y_cat = np.concatenate([obs.y_obs for obs in observations])
    n_obs = len(y_cat)
    sigma_hint = max(float(np.mean([obs.noise_std_hint for obs in observations])), 1e-4)

    all_names = hypothesis.free_physical_params + hypothesis.free_sensor_params
    k_params = len(all_names)

    if k_params == 0:
        try:
            y_pred = evaluate_hypothesis_predictions(
                hypothesis, observations, np.array([], dtype=float), seed=seed
            )
            res = y_pred - y_cat
            sigma_hat = max(float(np.sqrt(np.mean(res**2))), sigma_hint)
            ll = float(-0.5 * np.sum((res / sigma_hint) ** 2 + np.log(2.0 * np.pi * sigma_hint**2)))
            return HypothesisMLEFit(
                hypothesis_id=hypothesis.hypothesis_id,
                param_names=(),
                theta_hat={},
                phi_hat={},
                noise_sigma_hat=sigma_hat,
                log_likelihood=ll,
                aic=-2.0 * ll,
                bic=-2.0 * ll,
                jacobian=np.zeros((n_obs, 0)),
                cov_approx=np.zeros((0, 0)),
                converged=True,
                nfev=1,
                warnings=(),
            )
        except SimulationError as exc:
            return HypothesisMLEFit(
                hypothesis_id=hypothesis.hypothesis_id,
                param_names=(),
                theta_hat={},
                phi_hat={},
                noise_sigma_hat=1e6,
                log_likelihood=-1e12,
                aic=2e12,
                bic=2e12,
                jacobian=np.zeros((n_obs, 0)),
                cov_approx=np.zeros((0, 0)),
                converged=False,
                nfev=1,
                warnings=(str(exc),),
            )

    lower = np.array([hypothesis.param_bounds[n][0] for n in all_names], dtype=float)
    upper = np.array([hypothesis.param_bounds[n][1] for n in all_names], dtype=float)

    nom_map = hypothesis.model_spec.nominal_parameters()
    nom_map.update({"scale": 1.0, "bias": 0.0, "delay_s": 0.0})
    x_nom = np.array([nom_map[n] for n in all_names], dtype=float)

    rng = np.random.default_rng(np.random.SeedSequence(seed))
    starts = [np.clip(x_nom, lower, upper)]
    for _ in range(max(0, n_starts - 1)):
        starts.append(rng.uniform(lower, upper))

    def residual_fn(vec: np.ndarray) -> np.ndarray:
        try:
            y_pred = evaluate_hypothesis_predictions(hypothesis, observations, vec, seed=seed)
            return np.asarray((y_pred - y_cat) / sigma_hint, dtype=float)
        except SimulationError:
            return np.full(n_obs, 1e4, dtype=float)

    best = None
    total_nfev = 0
    for x0 in starts:
        opt = least_squares(
            residual_fn,
            x0=x0,
            bounds=(lower, upper),
            x_scale="jac",
            max_nfev=90,
            ftol=1e-7,
            xtol=1e-7,
        )
        total_nfev += int(opt.nfev)
        if best is None or opt.cost < best.cost:
            best = opt

    assert best is not None
    sse_std = float(np.sum(best.fun**2))
    ll = float(-0.5 * sse_std - 0.5 * n_obs * np.log(2.0 * np.pi * sigma_hint**2))
    sigma_hat = max(float(np.sqrt(np.mean((best.fun * sigma_hint) ** 2))), 1e-6)

    # Gauss-Newton covariance approximation at MLE
    jac = np.asarray(best.jac, dtype=float)
    jtj = jac.T @ jac + 1e-6 * np.eye(k_params)
    try:
        cov = np.linalg.inv(jtj)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(jtj)

    theta_hat = {
        name: float(best.x[i])
        for i, name in enumerate(all_names)
        if name in hypothesis.free_physical_params
    }
    phi_hat = {
        name: float(best.x[i])
        for i, name in enumerate(all_names)
        if name in hypothesis.free_sensor_params
    }

    k_eff = k_params + hypothesis.complexity_score
    aic = float(2.0 * k_eff - 2.0 * ll)
    bic = float(k_eff * np.log(max(n_obs, 1)) - 2.0 * ll)

    warnings: list[str] = []
    if not best.success:
        warnings.append(f"MLE optimization warning for {hypothesis.hypothesis_id}: {best.message}")

    return HypothesisMLEFit(
        hypothesis_id=hypothesis.hypothesis_id,
        param_names=all_names,
        theta_hat=theta_hat,
        phi_hat=phi_hat,
        noise_sigma_hat=sigma_hat,
        log_likelihood=ll,
        aic=aic,
        bic=bic,
        jacobian=jac,
        cov_approx=cov,
        converged=bool(best.success),
        nfev=total_nfev,
        warnings=tuple(warnings),
    )
