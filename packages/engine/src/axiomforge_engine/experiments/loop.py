"""Closed-loop active diagnostic investigation controller."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from axiomforge_engine.experiments.catalogue import CandidateExperiment
from axiomforge_engine.experiments.risk_designer import CandidateScore
from axiomforge_engine.experiments.strategies import SelectionStrategy, select_next_experiment
from axiomforge_engine.hypotheses import HypothesisSpec, build_hypothesis_library
from axiomforge_engine.inference import (
    CausalConfidence,
    DiagnosticResult,
    DiagnosticStatus,
    EpisodeObservation,
    run_cadi_diagnosis,
)
from axiomforge_engine.simulation import SimulationResult
from axiomforge_engine.systems import SystemFamily


class StoppingReason(StrEnum):
    """Explicit termination reason for active diagnostic loop."""

    CONFIDENT_DIAGNOSIS = "confident_diagnosis"
    IRREDUCIBLE_AMBIGUITY = "irreducible_ambiguity"
    BUDGET_EXHAUSTED = "budget_exhausted"
    PASSIVE_ONLY = "passive_only"


@dataclass(frozen=True)
class InvestigationStep:
    """Record of one active-experiment cycle."""

    step_index: int
    chosen_experiment: CandidateExperiment | None
    candidate_scores: tuple[CandidateScore, ...]
    diagnosis: DiagnosticResult
    cumulative_cost: float


@dataclass(frozen=True)
class ActiveInvestigationResult:
    """Full sequential trace and final CADI diagnosis."""

    final_diagnosis: DiagnosticResult
    stopping_reason: StoppingReason
    steps: tuple[InvestigationStep, ...]
    total_cost: float
    observations: tuple[EpisodeObservation, ...]


def run_active_investigation(
    family: SystemFamily,
    initial_observations: list[EpisodeObservation],
    candidates: list[CandidateExperiment],
    oracle_executor: Callable[[CandidateExperiment, int], SimulationResult],
    *,
    strategy: SelectionStrategy = SelectionStrategy.CADI_RISK_REDUCTION,
    hypotheses: list[HypothesisSpec] | None = None,
    max_experiments: int = 3,
    total_budget: float = 5.0,
    min_risk_reduction: float = 1e-3,
    confidence_threshold: float = 0.72,
    min_bayes_factor: float = 3.0,
    noise_std: float = 0.01,
    seed: int = 42,
) -> ActiveInvestigationResult:
    """Run closed-loop CADI: diagnose -> design experiment -> execute -> update -> stop."""
    lib = hypotheses or build_hypothesis_library(family)
    obs_list = list(initial_observations)
    remaining = list(candidates)
    steps: list[InvestigationStep] = []
    cum_cost = 0.0

    # Initial passive diagnosis
    diag = run_cadi_diagnosis(
        family,
        obs_list,
        hypotheses=lib,
        seed=seed,
        confidence_threshold=confidence_threshold,
        min_bayes_factor=min_bayes_factor,
        experimentally_verified=False,
    )
    steps.append(
        InvestigationStep(
            step_index=0,
            chosen_experiment=None,
            candidate_scores=(),
            diagnosis=diag,
            cumulative_cost=0.0,
        )
    )

    if strategy == SelectionStrategy.PASSIVE:
        return ActiveInvestigationResult(
            final_diagnosis=diag,
            stopping_reason=StoppingReason.PASSIVE_ONLY,
            steps=tuple(steps),
            total_cost=0.0,
            observations=tuple(obs_list),
        )

    if diag.status == DiagnosticStatus.IDENTIFIED:
        return ActiveInvestigationResult(
            final_diagnosis=diag,
            stopping_reason=StoppingReason.CONFIDENT_DIAGNOSIS,
            steps=tuple(steps),
            total_cost=0.0,
            observations=tuple(obs_list),
        )

    stopping = StoppingReason.BUDGET_EXHAUSTED
    for step_idx in range(1, max_experiments + 1):
        affordable = [c for c in remaining if cum_cost + c.cost <= total_budget + 1e-9]
        if not affordable:
            stopping = StoppingReason.BUDGET_EXHAUSTED
            break

        chosen, scores = select_next_experiment(
            strategy,
            diag,
            lib,
            affordable,
            noise_std=noise_std,
            seed=seed + step_idx * 31,
        )
        if chosen is None:
            stopping = StoppingReason.BUDGET_EXHAUSTED
            break

        if (
            strategy == SelectionStrategy.CADI_RISK_REDUCTION
            and scores
            and scores[0].expected_risk_reduction < min_risk_reduction
        ):
            stopping = StoppingReason.IRREDUCIBLE_AMBIGUITY
            break

        sim_res = oracle_executor(chosen, seed + step_idx * 101)
        new_obs = EpisodeObservation(
            excitation=chosen.excitation,
            time=sim_res.time,
            y_obs=sim_res.measured_position,
            t_span=chosen.t_span,
            dt=chosen.dt,
            initial_conditions=chosen.initial_conditions,
            noise_std_hint=noise_std,
        )
        obs_list.append(new_obs)
        cum_cost += chosen.cost
        remaining = [c for c in remaining if c.experiment_id != chosen.experiment_id]

        diag = run_cadi_diagnosis(
            family,
            obs_list,
            hypotheses=lib,
            seed=seed + step_idx * 17,
            confidence_threshold=confidence_threshold,
            min_bayes_factor=min_bayes_factor,
            experimentally_verified=True,
        )
        steps.append(
            InvestigationStep(
                step_index=step_idx,
                chosen_experiment=chosen,
                candidate_scores=tuple(scores),
                diagnosis=diag,
                cumulative_cost=cum_cost,
            )
        )

        if diag.status == DiagnosticStatus.IDENTIFIED:
            stopping = StoppingReason.CONFIDENT_DIAGNOSIS
            break
    else:
        stopping = StoppingReason.BUDGET_EXHAUSTED

    # Ensure causal confidence reflects whether active verification resolved diagnosis
    final_diag = diag
    if final_diag.status == DiagnosticStatus.IDENTIFIED and len(steps) > 1:
        from dataclasses import replace

        final_diag = replace(
            final_diag, causal_confidence=CausalConfidence.EXPERIMENTALLY_VERIFIED_CAUSE
        )

    return ActiveInvestigationResult(
        final_diagnosis=final_diag,
        stopping_reason=stopping,
        steps=tuple(steps),
        total_cost=cum_cost,
        observations=tuple(obs_list),
    )
