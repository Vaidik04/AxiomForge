"""Baseline diagnostic methods (AIC/BIC, GP discrepancy, sparse SINDy, residual heuristic)."""

from __future__ import annotations

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

from axiomforge_engine.discrepancy import analyze_discrepancy
from axiomforge_engine.hypotheses import HypothesisSpec
from axiomforge_engine.inference import EpisodeObservation, fit_hypothesis_mle


def baseline_aic_bic(
    hypotheses: list[HypothesisSpec],
    observations: list[EpisodeObservation],
    *,
    criterion: str = "bic",
    seed: int = 42,
) -> tuple[str, float, int]:
    """Select best hypothesis by AIC or BIC over multi-start bounded MLE."""
    candidates = [h for h in hypotheses if not h.is_open_set_fallback]
    fits = [
        fit_hypothesis_mle(h, observations, n_starts=2, seed=seed + i)
        for i, h in enumerate(candidates)
    ]
    total_calls = sum(f.nfev for f in fits)
    scores = np.array([f.aic if criterion == "aic" else f.bic for f in fits], dtype=float)
    best_idx = int(np.argmin(scores))
    weights = np.exp(-0.5 * np.clip(scores - scores[best_idx], 0.0, 200.0))
    prob = float(weights[best_idx] / np.sum(weights))
    return candidates[best_idx].hypothesis_id, prob, total_calls


def baseline_gp_discrepancy(
    time: np.ndarray,
    y_obs: np.ndarray,
    y_nom: np.ndarray,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Kennedy-O'Hagan style GP discrepancy model delta(t) = y_obs - y_nom."""
    kernel = RBF(length_scale=0.5) + WhiteKernel(noise_level=1e-4)
    gp = GaussianProcessRegressor(kernel=kernel, random_state=seed, normalize_y=True)
    x_t = time.reshape(-1, 1)
    delta = y_obs - y_nom
    gp.fit(x_t, delta)
    mean_d, std_d = gp.predict(x_t, return_std=True)
    return y_nom + mean_d, std_d


def baseline_sindy_sparse_physics(
    time: np.ndarray,
    y_obs: np.ndarray,
    u_input: np.ndarray,
    *,
    mass: float = 2.0,
    threshold: float = 0.08,
) -> dict[str, float]:
    """Sequential thresholded least-squares (STLSQ / PySINDy-style) over physics features."""
    dt = float(np.median(np.diff(time)))
    v = np.gradient(y_obs, dt)
    a = np.gradient(v, dt)
    rhs_target = u_input - mass * a

    # Candidate library: [x, v, tanh(v/0.05), |v|*v, x^3]
    theta = np.column_stack(
        [
            y_obs,
            v,
            np.tanh(v / 0.05),
            np.abs(v) * v,
            y_obs**3,
        ]
    )
    names = ("k", "c", "Fc", "cq", "k3")
    xi, _, _, _ = np.linalg.lstsq(theta, rhs_target, rcond=None)
    for _ in range(5):
        small = np.abs(xi) < threshold
        xi[small] = 0.0
        active = ~small
        if not np.any(active):
            break
        xi[active], _, _, _ = np.linalg.lstsq(theta[:, active], rhs_target, rcond=None)
    return {name: float(val) for name, val in zip(names, xi, strict=True)}


def baseline_residual_heuristic(
    time: np.ndarray,
    y_obs: np.ndarray,
    y_nom: np.ndarray,
    *,
    noise_std: float = 0.01,
) -> str:
    """Rule-based residual signature classifier baseline."""
    rep = analyze_discrepancy(time, y_obs, y_nom, noise_std=noise_std)
    if not rep.discrepancy_detected:
        return "H0"
    if "systematic_bias" in rep.triggered_checks:
        return "H6"
    if rep.metrics.periodicity_ratio > 0.35:
        return "H1"
    return "H2"
