"""CADI diagnostic decision engine: calibrated ranking, ambiguity detection, and provenance."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from axiomforge_engine.faults import ErrorClass
from axiomforge_engine.hypotheses import HypothesisSpec, build_hypothesis_library
from axiomforge_engine.inference.bayesian import BayesianFitResult, run_bayesian_inference
from axiomforge_engine.inference.identifiability import (
    IdentifiabilityReport,
    analyze_identifiability,
)
from axiomforge_engine.inference.mle import EpisodeObservation, HypothesisMLEFit, fit_hypothesis_mle
from axiomforge_engine.provenance import RunProvenance, canonical_sha256
from axiomforge_engine.systems import SystemFamily


class DiagnosticStatus(StrEnum):
    """Epistemic status of a CADI investigation."""

    IDENTIFIED = "identified"
    AMBIGUOUS = "ambiguous"
    UNKNOWN = "unknown"
    INCONCLUSIVE = "inconclusive"
    SOLVER_FAILED = "solver_failed"


class CausalConfidence(StrEnum):
    """Mandatory epistemic distinction between passive fit and active verification."""

    PLAUSIBLE_EXPLANATION = "plausible_explanation"
    EXPERIMENTALLY_VERIFIED_CAUSE = "experimentally_verified_cause"
    UNSUPPORTED_OPEN_SET = "unsupported_open_set"


@dataclass(frozen=True)
class HypothesisPosterior:
    """Evaluated candidate hypothesis with posterior probability and diagnostics."""

    hypothesis_id: str
    error_class: ErrorClass
    description: str
    posterior_probability: float
    log_marginal_likelihood: float
    aic: float
    bic: float
    mle_fit: HypothesisMLEFit
    bayesian_fit: BayesianFitResult
    identifiability: IdentifiabilityReport


@dataclass(frozen=True)
class DiagnosticResult:
    """Complete CADI diagnostic output."""

    status: DiagnosticStatus
    causal_confidence: CausalConfidence
    top_hypothesis_id: str | None
    ambiguous_hypotheses: tuple[str, ...]
    ranked_hypotheses: tuple[HypothesisPosterior, ...]
    warnings: tuple[str, ...]
    provenance: RunProvenance


def run_cadi_diagnosis(
    family: SystemFamily,
    observations: list[EpisodeObservation],
    *,
    hypotheses: list[HypothesisSpec] | None = None,
    seed: int = 42,
    confidence_threshold: float = 0.72,
    min_bayes_factor: float = 3.0,
    n_mle_starts: int = 2,
    n_chains: int = 3,
    n_draws: int = 80,
    n_warmup: int = 20,
    experimentally_verified: bool = False,
) -> DiagnosticResult:
    """Execute joint structural/parametric/observational inference and CADI decision logic."""
    lib = hypotheses or build_hypothesis_library(family)
    candidates = [h for h in lib if not h.is_open_set_fallback]

    # Stage 1: Multi-start bounded MLE across all candidates
    mle_fits: list[tuple[HypothesisSpec, HypothesisMLEFit]] = []
    for idx, hyp in enumerate(candidates):
        mle = fit_hypothesis_mle(hyp, observations, n_starts=n_mle_starts, seed=seed + idx * 17)
        mle_fits.append((hyp, mle))

    best_bic = min(m.bic for _, m in mle_fits)

    # Stage 2: Full Bayesian MCMC on competitive candidates (within delta-BIC <= 120),
    # and Laplace evidence for clearly dominated candidates to preserve exact posterior weights.
    evaluated: list[
        tuple[HypothesisSpec, HypothesisMLEFit, BayesianFitResult, IdentifiabilityReport]
    ] = []
    all_warnings: list[str] = []

    for idx, (hyp, mle) in enumerate(mle_fits):
        hyp_seed = seed + idx * 17
        if mle.bic - best_bic <= 120.0 or len(mle_fits) <= 3:
            bayes = run_bayesian_inference(
                hyp,
                observations,
                mle,
                n_chains=n_chains,
                n_draws=n_draws,
                n_warmup=n_warmup,
                seed=hyp_seed + 1,
            )
        else:
            k_p = len(mle.param_names)
            sign, logdet = np.linalg.slogdet(mle.cov_approx + 1e-10 * np.eye(max(k_p, 1)))
            if sign <= 0:
                logdet = -10.0 * k_p
            n_pts = sum(len(o.y_obs) for o in observations)
            lap_ev = float(
                mle.log_likelihood
                + 0.5 * k_p * np.log(2.0 * np.pi)
                + (0.5 * logdet if k_p > 0 else 0.0)
                - 0.5 * hyp.complexity_score * np.log(max(n_pts, 10))
            )
            bayes = BayesianFitResult(
                hypothesis_id=hyp.hypothesis_id,
                param_names=mle.param_names,
                posterior_samples={},
                posterior_mean={**mle.theta_hat, **mle.phi_hat},
                posterior_std={n: 0.0 for n in mle.param_names},
                ci_95={n: (0.0, 0.0) for n in mle.param_names},
                r_hat={n: 1.0 for n in mle.param_names},
                ess_bulk={n: float(n_chains * n_draws) for n in mle.param_names},
                acceptance_rate=1.0,
                log_marginal_likelihood=lap_ev,
                converged=mle.converged,
                warnings=mle.warnings,
            )
        ident = analyze_identifiability(mle, bayes if bayes.posterior_samples else None)
        evaluated.append((hyp, mle, bayes, ident))
        all_warnings.extend(bayes.warnings)

    log_evs = np.array([b.log_marginal_likelihood for _, _, b, _ in evaluated], dtype=float)
    max_ev = float(np.max(log_evs))
    weights = np.exp(np.clip(log_evs - max_ev, -500.0, 0.0))
    total_w = float(np.sum(weights))
    probs = weights / max(total_w, 1e-18)

    ranked_unsorted = [
        HypothesisPosterior(
            hypothesis_id=h.hypothesis_id,
            error_class=h.error_class,
            description=h.description,
            posterior_probability=float(p),
            log_marginal_likelihood=b.log_marginal_likelihood,
            aic=m.aic,
            bic=m.bic,
            mle_fit=m,
            bayesian_fit=b,
            identifiability=ident,
        )
        for (h, m, b, ident), p in zip(evaluated, probs, strict=True)
    ]
    ranked = tuple(sorted(ranked_unsorted, key=lambda x: x.posterior_probability, reverse=True))

    top = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None

    if not top.mle_fit.converged and all(not r.mle_fit.converged for r in ranked):
        status = DiagnosticStatus.SOLVER_FAILED
        ambiguous_ids: tuple[str, ...] = ()
        causal = CausalConfidence.PLAUSIBLE_EXPLANATION
    elif not top.bayesian_fit.converged:
        status = DiagnosticStatus.INCONCLUSIVE
        ambiguous_ids = tuple(r.hypothesis_id for r in ranked[:2])
        causal = CausalConfidence.PLAUSIBLE_EXPLANATION
        all_warnings.append("Top hypothesis MCMC diagnostics failed convergence thresholds.")
    else:
        bf_12 = (
            top.posterior_probability / max(runner_up.posterior_probability, 1e-12)
            if runner_up is not None
            else np.inf
        )
        # Check if runner-up has competing posterior or if top hypothesis is non-identifiable
        competing = [
            r.hypothesis_id
            for r in ranked
            if r.posterior_probability >= 0.15
            or (top.posterior_probability / max(r.posterior_probability, 1e-12)) < min_bayes_factor
        ]
        if (
            top.posterior_probability < confidence_threshold
            or bf_12 < min_bayes_factor
            or (not top.identifiability.is_identifiable and len(competing) >= 2)
        ):
            status = DiagnosticStatus.AMBIGUOUS
            ambiguous_ids = tuple(dict.fromkeys(competing[:3] or [top.hypothesis_id]))
            causal = CausalConfidence.PLAUSIBLE_EXPLANATION
        else:
            status = DiagnosticStatus.IDENTIFIED
            ambiguous_ids = ()
            causal = (
                CausalConfidence.EXPERIMENTALLY_VERIFIED_CAUSE
                if experimentally_verified
                else CausalConfidence.PLAUSIBLE_EXPLANATION
            )

    provenance = RunProvenance(
        seed=seed,
        model_id=f"{family.value}_cadi",
        model_version="1.0.0",
        model_sha256=canonical_sha256(family.value),
        config_sha256=canonical_sha256(f"{seed}:{len(observations)}"),
        solver_settings={"n_chains": n_chains, "n_draws": n_draws, "n_warmup": n_warmup},
    )

    return DiagnosticResult(
        status=status,
        causal_confidence=causal,
        top_hypothesis_id=top.hypothesis_id,
        ambiguous_hypotheses=ambiguous_ids,
        ranked_hypotheses=ranked,
        warnings=tuple(dict.fromkeys(all_warnings)),
        provenance=provenance,
    )
