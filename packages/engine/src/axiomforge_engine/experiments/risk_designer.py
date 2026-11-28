"""CADI experiment selection by expected diagnostic-risk reduction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from axiomforge_engine.experiments.catalogue import CandidateExperiment
from axiomforge_engine.hypotheses import HypothesisSpec
from axiomforge_engine.inference import DiagnosticResult, HypothesisPosterior
from axiomforge_engine.simulation import SimulationError, simulate_model
from axiomforge_engine.simulation.sensor import SensorConfig


@dataclass(frozen=True)
class CandidateScore:
    """Diagnostic value score for a single candidate experiment."""

    experiment_id: str
    expected_risk_reduction: float
    risk_reduction_per_cost: float
    expected_information_gain: float
    cost: float
    predicted_means: dict[str, np.ndarray]


def diagnostic_decision_risk(
    probs: np.ndarray,
    *,
    ambiguity_penalty: float = 0.35,
) -> float:
    """Compute Bayes risk R(D) = min_{H_hat} E[L(H_hat, H) | D].

    Actions are: pick any single hypothesis (loss 0 if right, 1 if wrong)
    or declare AMBIGUOUS (fixed loss = ambiguity_penalty).
    """
    best_single = float(1.0 - np.max(probs))
    return min(best_single, ambiguity_penalty)


def _sample_hypothesis_params(
    post: HypothesisPosterior,
    hyp: HypothesisSpec,
    n_draws: int,
    rng: np.random.Generator,
) -> list[dict[str, float]]:
    if not hyp.free_physical_params and not hyp.free_sensor_params:
        return [{} for _ in range(n_draws)]

    names = hyp.free_physical_params + hyp.free_sensor_params
    samples = post.bayesian_fit.posterior_samples
    if samples:
        flat_len = samples[names[0]].size
        idxs = rng.integers(0, flat_len, size=n_draws)
        return [{n: float(samples[n].ravel()[idx]) for n in names} for idx in idxs]
    merged = {**post.mle_fit.theta_hat, **post.mle_fit.phi_hat}
    return [dict(merged) for _ in range(n_draws)]


def score_candidates_by_risk_reduction(
    diagnosis: DiagnosticResult,
    hypotheses: list[HypothesisSpec],
    candidates: list[CandidateExperiment],
    *,
    n_posterior_draws: int = 8,
    noise_std: float = 0.01,
    ambiguity_penalty: float = 0.35,
    epsilon: float = 1e-6,
    seed: int = 42,
) -> list[CandidateScore]:
    """Score feasible candidates by (R(D) - E_{y_a}[R(D U (a, y_a))]) / (C(a) + eps)."""
    hyp_map = {h.hypothesis_id: h for h in hypotheses if not h.is_open_set_fallback}
    surviving = [
        p
        for p in diagnosis.ranked_hypotheses
        if p.posterior_probability >= 0.02 and p.hypothesis_id in hyp_map
    ]
    if not surviving:
        surviving = list(diagnosis.ranked_hypotheses[:2])

    prior_probs = np.array([p.posterior_probability for p in surviving], dtype=float)
    prior_probs /= np.sum(prior_probs)
    current_risk = diagnostic_decision_risk(prior_probs, ambiguity_penalty=ambiguity_penalty)

    rng = np.random.default_rng(np.random.SeedSequence(seed))
    param_draws = [
        _sample_hypothesis_params(p, hyp_map[p.hypothesis_id], n_posterior_draws, rng)
        for p in surviving
    ]

    scores: list[CandidateScore] = []
    for cand in candidates:
        # Simulate trajectories for each surviving hypothesis & draw
        m = len(surviving)
        trajs: list[list[np.ndarray]] = []
        pred_means: dict[str, np.ndarray] = {}

        for i, post in enumerate(surviving):
            hyp = hyp_map[post.hypothesis_id]
            assert hyp.model_spec is not None
            h_trajs: list[np.ndarray] = []
            for d_idx in range(n_posterior_draws):
                pvals = param_draws[i][d_idx]
                phys = {k: pvals[k] for k in hyp.free_physical_params}
                sens = SensorConfig(
                    scale=pvals.get("scale", 1.0),
                    bias=pvals.get("bias", 0.0),
                    delay_s=pvals.get("delay_s", 0.0),
                    noise_std=0.0,
                )
                try:
                    sim = simulate_model(
                        hyp.model_spec,
                        excitation=cand.excitation,
                        t_span=cand.t_span,
                        dt=cand.dt,
                        initial_conditions=cand.initial_conditions,
                        parameter_overrides=phys,
                        sensor=sens,
                        seed=seed,
                        experiment_id=cand.experiment_id,
                    )
                    h_trajs.append(sim.measured_position)
                except SimulationError:
                    n_pts = round((cand.t_span[1] - cand.t_span[0]) / cand.dt) + 1
                    h_trajs.append(np.zeros(n_pts, dtype=float))
            trajs.append(h_trajs)
            pred_means[post.hypothesis_id] = np.mean(np.stack(h_trajs, axis=0), axis=0)

        # Pre-posterior Monte Carlo expectation over (H_true, y_a)
        expected_post_risk = 0.0
        eig_acc = 0.0
        prior_entropy = float(-np.sum(prior_probs * np.log(np.maximum(prior_probs, 1e-12))))
        inv_var = 1.0 / max(noise_std**2, 1e-8)

        for i in range(m):
            p_i = float(prior_probs[i])
            for d_idx in range(n_posterior_draws):
                y_virt = trajs[i][d_idx] + rng.normal(0.0, noise_std, size=trajs[i][d_idx].shape)
                # Marginal likelihood under each surviving hypothesis j across its draws
                log_marg = np.zeros(m, dtype=float)
                for j in range(m):
                    lls = np.array(
                        [
                            -0.5 * inv_var * float(np.sum((y_virt - trajs[j][s]) ** 2))
                            for s in range(n_posterior_draws)
                        ],
                        dtype=float,
                    )
                    m_ll = float(np.max(lls))
                    log_marg[j] = m_ll + float(np.log(np.mean(np.exp(lls - m_ll))))

                log_post = np.log(np.maximum(prior_probs, 1e-12)) + log_marg
                log_post -= float(np.max(log_post))
                post_p = np.exp(log_post)
                post_p /= float(np.sum(post_p))

                w = p_i / n_posterior_draws
                expected_post_risk += w * diagnostic_decision_risk(
                    post_p, ambiguity_penalty=ambiguity_penalty
                )
                post_ent = float(-np.sum(post_p * np.log(np.maximum(post_p, 1e-12))))
                eig_acc += w * (prior_entropy - post_ent)

        risk_red = max(0.0, current_risk - expected_post_risk)
        scores.append(
            CandidateScore(
                experiment_id=cand.experiment_id,
                expected_risk_reduction=float(risk_red),
                risk_reduction_per_cost=float(risk_red / (cand.cost + epsilon)),
                expected_information_gain=float(max(0.0, eig_acc)),
                cost=cand.cost,
                predicted_means=pred_means,
            )
        )

    scores.sort(key=lambda s: s.risk_reduction_per_cost, reverse=True)
    return scores
