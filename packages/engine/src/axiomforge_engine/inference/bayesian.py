"""Bayesian parameter and marginal-likelihood inference with explicit convergence diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from axiomforge_engine.hypotheses import HypothesisSpec
from axiomforge_engine.inference.mle import (
    EpisodeObservation,
    HypothesisMLEFit,
    evaluate_hypothesis_predictions,
)
from axiomforge_engine.simulation import SimulationError


@dataclass(frozen=True)
class BayesianFitResult:
    """Posterior samples, convergence diagnostics (R-hat, ESS), and Laplace marginal likelihood."""

    hypothesis_id: str
    param_names: tuple[str, ...]
    posterior_samples: dict[str, np.ndarray]  # shape (n_chains, n_draws)
    posterior_mean: dict[str, float]
    posterior_std: dict[str, float]
    ci_95: dict[str, tuple[float, float]]
    r_hat: dict[str, float]
    ess_bulk: dict[str, float]
    acceptance_rate: float
    log_marginal_likelihood: float
    converged: bool
    warnings: tuple[str, ...]


def _split_rhat(chains: np.ndarray) -> float:
    """Compute Gelman-Rubin split R-hat for shape (n_chains, n_draws)."""
    m, n = chains.shape
    if n < 8 or m < 2:
        return 1.0
    half = n // 2
    split = np.concatenate([chains[:, :half], chains[:, half : 2 * half]], axis=0)
    _m_s, n_s = split.shape
    chain_means = np.mean(split, axis=1)
    b_var = n_s * np.var(chain_means, ddof=1)
    w_var = np.mean(np.var(split, axis=1, ddof=1))
    if w_var <= 1e-18:
        return 1.0
    var_hat = ((n_s - 1.0) / n_s) * w_var + (1.0 / n_s) * b_var
    return float(np.sqrt(max(var_hat / w_var, 1.0)))


def _ess_estimate(chains: np.ndarray) -> float:
    """Conservative autocorrelation-based ESS across chains."""
    m, n = chains.shape
    total = float(m * n)
    if n < 10:
        return total
    tau_int = 1.0
    for c in range(m):
        x = chains[c] - np.mean(chains[c])
        var = float(np.dot(x, x))
        if var <= 1e-18:
            continue
        rho1 = float(np.dot(x[:-1], x[1:]) / var)
        rho1 = max(min(rho1, 0.98), -0.98)
        tau_int = max(tau_int, (1.0 + rho1) / max(1.0 - rho1, 0.02))
    return float(total / tau_int)


def _student_t_logpdf(
    diff: np.ndarray, inv_cov: np.ndarray, logdet_cov: float, df: float = 6.0
) -> float:
    k = len(diff)
    quad = float(diff @ inv_cov @ diff)
    return float(-0.5 * logdet_cov - 0.5 * (df + k) * np.log1p(quad / df))


def run_bayesian_inference(
    hypothesis: HypothesisSpec,
    observations: list[EpisodeObservation],
    mle_fit: HypothesisMLEFit,
    *,
    n_chains: int = 4,
    n_draws: int = 120,
    n_warmup: int = 30,
    seed: int = 42,
) -> BayesianFitResult:
    """Sample P(theta, phi | D, H) via hybrid Student-t independence + RW Metropolis-Hastings.

    Records explicit split R-hat and ESS diagnostics; never suppresses convergence failures.
    """
    names = mle_fit.param_names
    k = len(names)
    if k == 0:
        return BayesianFitResult(
            hypothesis_id=hypothesis.hypothesis_id,
            param_names=(),
            posterior_samples={},
            posterior_mean={},
            posterior_std={},
            ci_95={},
            r_hat={},
            ess_bulk={},
            acceptance_rate=1.0,
            log_marginal_likelihood=mle_fit.log_likelihood,
            converged=mle_fit.converged,
            warnings=mle_fit.warnings,
        )

    y_cat = np.concatenate([obs.y_obs for obs in observations])
    sigma_obs = max(float(np.mean([obs.noise_std_hint for obs in observations])), 1e-4)

    lower = np.array([hypothesis.param_bounds[n][0] for n in names], dtype=float)
    upper = np.array([hypothesis.param_bounds[n][1] for n in names], dtype=float)
    merged_mle = {**mle_fit.theta_hat, **mle_fit.phi_hat}
    x_mle = np.array([merged_mle[n] for n in names], dtype=float)

    # Weakly informative uniform prior over valid physical bounds
    log_prior_const = float(-np.sum(np.log(np.maximum(upper - lower, 1e-12))))

    def log_post(vec: np.ndarray) -> float:
        if np.any(vec < lower) or np.any(vec > upper):
            return -np.inf
        try:
            y_pred = evaluate_hypothesis_predictions(hypothesis, observations, vec, seed=seed)
            res = (y_pred - y_cat) / sigma_obs
            ll = float(
                -0.5 * np.sum(res**2) - 0.5 * len(y_cat) * np.log(2.0 * np.pi * sigma_obs**2)
            )
            return ll + log_prior_const
        except SimulationError:
            return -np.inf

    def _reflect(vec: np.ndarray) -> np.ndarray:
        out = vec.copy()
        span = np.maximum(upper - lower, 1e-12)
        for idx in range(len(out)):
            if out[idx] < lower[idx]:
                out[idx] = lower[idx] + ((lower[idx] - out[idx]) % span[idx])
            elif out[idx] > upper[idx]:
                out[idx] = upper[idx] - ((out[idx] - upper[idx]) % span[idx])
        return np.asarray(np.clip(out, lower, upper), dtype=float)

    cov_prop = 0.35 * (mle_fit.cov_approx + 1e-8 * np.eye(k))
    chol = np.linalg.cholesky(cov_prop)
    inv_cov = np.linalg.inv(cov_prop)
    _, logdet_cov = np.linalg.slogdet(cov_prop)
    df_t = 12.0

    root_seq = np.random.SeedSequence(seed)
    chain_seqs = root_seq.spawn(n_chains)

    chains = np.zeros((n_chains, n_draws, k), dtype=float)
    total_acc = 0
    total_steps = n_chains * n_draws

    for c_idx in range(n_chains):
        rng = np.random.default_rng(chain_seqs[c_idx])
        cur = _reflect(x_mle + 0.25 * (chol @ rng.normal(0.0, 1.0, size=k)))
        cur_lp = log_post(cur)
        rw_scale = 0.9 / np.sqrt(max(k, 1))
        win_acc = 0
        win_n = 0

        for step in range(n_warmup + n_draws):
            is_indep = step % 2 == 0
            if is_indep:
                chi_scale = np.sqrt(df_t / rng.chisquare(df_t))
                prop = x_mle + chi_scale * (chol @ rng.normal(0.0, 1.0, size=k))
                prop_lp = log_post(prop)
                if np.isfinite(prop_lp):
                    lq_cur = _student_t_logpdf(cur - x_mle, inv_cov, logdet_cov, df_t)
                    lq_prop = _student_t_logpdf(prop - x_mle, inv_cov, logdet_cov, df_t)
                    log_alpha = (prop_lp - cur_lp) + (lq_cur - lq_prop)
                else:
                    log_alpha = -np.inf
            else:
                prop = _reflect(cur + rw_scale * (chol @ rng.normal(0.0, 1.0, size=k)))
                prop_lp = log_post(prop)
                log_alpha = prop_lp - cur_lp if np.isfinite(prop_lp) else -np.inf

            accepted = bool(np.isfinite(log_alpha) and np.log(rng.uniform()) < log_alpha)
            if accepted:
                cur = prop
                cur_lp = prop_lp
            if step < n_warmup:
                if not is_indep:
                    win_n += 1
                    if accepted:
                        win_acc += 1
                    if win_n >= 10:
                        rate = win_acc / win_n
                        if rate < 0.25:
                            rw_scale *= 0.7
                        elif rate > 0.55:
                            rw_scale *= 1.25
                        win_acc = 0
                        win_n = 0
            else:
                if accepted:
                    total_acc += 1
                chains[c_idx, step - n_warmup, :] = cur

    acc_rate = float(total_acc / max(total_steps, 1))
    samples_dict: dict[str, np.ndarray] = {}
    post_mean: dict[str, float] = {}
    post_std: dict[str, float] = {}
    ci_95: dict[str, tuple[float, float]] = {}
    r_hat: dict[str, float] = {}
    ess_bulk: dict[str, float] = {}
    warnings: list[str] = list(mle_fit.warnings)

    for i, name in enumerate(names):
        c_mat = chains[:, :, i]
        samples_dict[name] = c_mat
        flat = c_mat.ravel()
        post_mean[name] = float(np.mean(flat))
        post_std[name] = float(np.std(flat, ddof=1))
        q_lo, q_hi = np.percentile(flat, [2.5, 97.5])
        ci_95[name] = (float(q_lo), float(q_hi))
        rh = _split_rhat(c_mat)
        eb = _ess_estimate(c_mat)
        r_hat[name] = rh
        ess_bulk[name] = eb
        if rh > 1.08:
            warnings.append(f"High R-hat ({rh:.3f}) for parameter '{name}'.")
        if eb < 60.0:
            warnings.append(f"Low ESS ({eb:.1f}) for parameter '{name}'.")

    if acc_rate < 0.05 or acc_rate > 0.90:
        warnings.append(f"Suboptimal MCMC acceptance rate ({acc_rate:.2f}).")

    # Laplace marginal log-likelihood with Occam complexity penalty
    sign, logdet = np.linalg.slogdet(mle_fit.cov_approx + 1e-10 * np.eye(k))
    if sign <= 0:
        logdet = -10.0 * k
    laplace_log_ev = float(
        mle_fit.log_likelihood
        + log_prior_const
        + 0.5 * k * np.log(2.0 * np.pi)
        + 0.5 * logdet
        - 0.5 * hypothesis.complexity_score * np.log(max(len(y_cat), 10))
    )

    converged = (
        mle_fit.converged
        and all(rh <= 1.15 for rh in r_hat.values())
        and all(eb >= 25.0 for eb in ess_bulk.values())
    )

    return BayesianFitResult(
        hypothesis_id=hypothesis.hypothesis_id,
        param_names=names,
        posterior_samples=samples_dict,
        posterior_mean=post_mean,
        posterior_std=post_std,
        ci_95=ci_95,
        r_hat=r_hat,
        ess_bulk=ess_bulk,
        acceptance_rate=acc_rate,
        log_marginal_likelihood=laplace_log_ev,
        converged=converged,
        warnings=tuple(warnings),
    )
