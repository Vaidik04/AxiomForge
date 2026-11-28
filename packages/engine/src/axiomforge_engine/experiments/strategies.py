"""Experiment selection comparison strategies (CADI, EIG, Fisher, Random, Passive)."""

from __future__ import annotations

from enum import StrEnum

import numpy as np

from axiomforge_engine.experiments.catalogue import CandidateExperiment
from axiomforge_engine.experiments.risk_designer import (
    CandidateScore,
    score_candidates_by_risk_reduction,
)
from axiomforge_engine.hypotheses import HypothesisSpec
from axiomforge_engine.inference import DiagnosticResult


class SelectionStrategy(StrEnum):
    """Experiment selection strategies for evaluation."""

    CADI_RISK_REDUCTION = "cadi_risk_reduction"
    EXPECTED_INFORMATION_GAIN = "eig"
    FISHER_INFORMATION = "fisher"
    RANDOM = "random"
    PASSIVE = "passive"


def select_next_experiment(
    strategy: SelectionStrategy,
    diagnosis: DiagnosticResult,
    hypotheses: list[HypothesisSpec],
    candidates: list[CandidateExperiment],
    *,
    noise_std: float = 0.01,
    seed: int = 42,
) -> tuple[CandidateExperiment | None, list[CandidateScore]]:
    """Select the next experiment according to the requested strategy."""
    if strategy == SelectionStrategy.PASSIVE or not candidates:
        return None, []

    if strategy == SelectionStrategy.RANDOM:
        rng = np.random.default_rng(np.random.SeedSequence(seed))
        chosen = candidates[int(rng.integers(0, len(candidates)))]
        return chosen, []

    scores = score_candidates_by_risk_reduction(
        diagnosis,
        hypotheses,
        candidates,
        noise_std=noise_std,
        seed=seed,
    )
    cand_map = {c.experiment_id: c for c in candidates}

    if strategy == SelectionStrategy.CADI_RISK_REDUCTION:
        return cand_map[scores[0].experiment_id], scores

    if strategy == SelectionStrategy.EXPECTED_INFORMATION_GAIN:
        best = max(scores, key=lambda s: s.expected_information_gain / (s.cost + 1e-6))
        return cand_map[best.experiment_id], scores

    if strategy == SelectionStrategy.FISHER_INFORMATION:
        # Pairwise L2 separation between top-2 surviving hypotheses normalized by cost
        top_ids = [r.hypothesis_id for r in diagnosis.ranked_hypotheses[:2]]
        if len(top_ids) < 2:
            return cand_map[scores[0].experiment_id], scores

        def sep_score(sc: CandidateScore) -> float:
            y1 = sc.predicted_means.get(top_ids[0])
            y2 = sc.predicted_means.get(top_ids[1])
            if y1 is None or y2 is None:
                return 0.0
            return float(np.sum((y1 - y2) ** 2)) / (sc.cost + 1e-6)

        best = max(scores, key=sep_score)
        return cand_map[best.experiment_id], scores

    raise ValueError(f"Unsupported strategy: {strategy}")
