"""Active experiment intelligence and closed-loop CADI."""

from axiomforge_engine.experiments.catalogue import (
    CandidateExperiment,
    FeasibilityConstraints,
    build_candidate_catalogue,
)
from axiomforge_engine.experiments.loop import (
    ActiveInvestigationResult,
    InvestigationStep,
    StoppingReason,
    run_active_investigation,
)
from axiomforge_engine.experiments.risk_designer import (
    CandidateScore,
    diagnostic_decision_risk,
    score_candidates_by_risk_reduction,
)
from axiomforge_engine.experiments.strategies import SelectionStrategy, select_next_experiment

__all__ = [
    "ActiveInvestigationResult",
    "CandidateExperiment",
    "CandidateScore",
    "FeasibilityConstraints",
    "InvestigationStep",
    "SelectionStrategy",
    "StoppingReason",
    "build_candidate_catalogue",
    "diagnostic_decision_risk",
    "run_active_investigation",
    "score_candidates_by_risk_reduction",
    "select_next_experiment",
]
