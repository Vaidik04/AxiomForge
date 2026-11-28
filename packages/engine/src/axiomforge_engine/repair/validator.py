"""Held-out and unseen-condition validation of repaired physical models."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from axiomforge_engine.inference import EpisodeObservation
from axiomforge_engine.repair.proposal import ApprovalStatus, ModelRepairProposal
from axiomforge_engine.simulation import simulate_model
from axiomforge_engine.specs import ModelSpec


class RepairValidationReport(BaseModel):
    """Comparison of original vs repaired model on held-out / unseen trajectories."""

    model_config = ConfigDict(frozen=True)

    proposal_id: str
    n_validation_episodes: int
    original_mean_rmse: float
    repaired_mean_rmse: float
    rmse_improvement_ratio: float
    repaired_beats_original: bool
    approval_status: ApprovalStatus
    ready_for_promotion: bool


def validate_repair_proposal(
    original_spec: ModelSpec,
    proposal: ModelRepairProposal,
    held_out_observations: list[EpisodeObservation],
    *,
    seed: int = 42,
) -> RepairValidationReport:
    """Evaluate repaired vs original model across held-out & unseen-condition trajectories."""
    if not held_out_observations:
        raise ValueError("At least one held-out observation is required for repair validation.")

    orig_rmses: list[float] = []
    rep_rmses: list[float] = []

    for idx, obs in enumerate(held_out_observations):
        sim_orig = simulate_model(
            original_spec,
            excitation=obs.excitation,
            t_span=obs.t_span,
            dt=obs.dt,
            initial_conditions=obs.initial_conditions,
            seed=seed + idx,
        )
        sim_rep = simulate_model(
            proposal.repaired_spec,
            excitation=obs.excitation,
            t_span=obs.t_span,
            dt=obs.dt,
            initial_conditions=obs.initial_conditions,
            seed=seed + idx,
        )
        orig_rmses.append(float(np.sqrt(np.mean((sim_orig.position - obs.y_obs) ** 2))))
        rep_rmses.append(float(np.sqrt(np.mean((sim_rep.position - obs.y_obs) ** 2))))

    orig_mean = float(np.mean(orig_rmses))
    rep_mean = float(np.mean(rep_rmses))
    beats = rep_mean < orig_mean
    improvement = (orig_mean - rep_mean) / max(orig_mean, 1e-12)
    ready = beats and proposal.approval_status == ApprovalStatus.APPROVED

    return RepairValidationReport(
        proposal_id=proposal.proposal_id,
        n_validation_episodes=len(held_out_observations),
        original_mean_rmse=orig_mean,
        repaired_mean_rmse=rep_mean,
        rmse_improvement_ratio=float(improvement),
        repaired_beats_original=beats,
        approval_status=proposal.approval_status,
        ready_for_promotion=ready,
    )
