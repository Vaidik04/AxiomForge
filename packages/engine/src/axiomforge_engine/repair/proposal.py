"""Explicit model repair proposals with mandatory human-approval guardrails."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from axiomforge_engine.inference import CausalConfidence
from axiomforge_engine.specs import ModelSpec


class ApprovalStatus(StrEnum):
    """Human review status for proposed model repairs."""

    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    REJECTED = "rejected"


class ModelRepairProposal(BaseModel):
    """Explicit equation and parameter correction proposal requiring human approval."""

    model_config = ConfigDict(frozen=True)

    proposal_id: str
    hypothesis_id: str
    original_model_id: str
    original_version: str
    repaired_spec: ModelSpec
    parameter_changes: dict[str, tuple[float | None, float]]
    equation_changes: dict[str, tuple[str | None, str]]
    causal_confidence: CausalConfidence
    requires_human_approval: bool = True
    certified_for_safety_critical_control: bool = False
    approval_status: ApprovalStatus = ApprovalStatus.PENDING_REVIEW
    reviewed_by: str | None = None
    review_note: str | None = None
    reviewed_at_utc: datetime | None = None
    warnings: tuple[str, ...] = Field(default_factory=tuple)

    def approve(self, reviewer_id: str, note: str = "") -> ModelRepairProposal:
        """Record explicit human approval for this repair proposal."""
        if not reviewer_id.strip():
            raise ValueError("reviewer_id is required for human approval.")
        return self.model_copy(
            update={
                "approval_status": ApprovalStatus.APPROVED,
                "reviewed_by": reviewer_id,
                "review_note": note,
                "reviewed_at_utc": datetime.now(UTC),
            }
        )

    def reject(self, reviewer_id: str, reason: str) -> ModelRepairProposal:
        """Record explicit human rejection for this repair proposal."""
        if not reviewer_id.strip() or not reason.strip():
            raise ValueError("reviewer_id and reason are required for rejection.")
        return self.model_copy(
            update={
                "approval_status": ApprovalStatus.REJECTED,
                "reviewed_by": reviewer_id,
                "review_note": reason,
                "reviewed_at_utc": datetime.now(UTC),
            }
        )


def build_repair_proposal(
    proposal_id: str,
    *,
    original_spec: ModelSpec,
    repaired_spec: ModelSpec,
    hypothesis_id: str,
    causal_confidence: CausalConfidence,
) -> ModelRepairProposal:
    """Construct a diffed ModelRepairProposal from original and repaired ModelSpecs."""
    orig_p = original_spec.nominal_parameters()
    rep_p = repaired_spec.nominal_parameters()
    param_diff: dict[str, tuple[float | None, float]] = {}
    for k, new_val in rep_p.items():
        old_val = orig_p.get(k)
        if old_val is None or abs(old_val - new_val) > 1e-12:
            param_diff[k] = (old_val, new_val)

    eq_diff: dict[str, tuple[str | None, str]] = {}
    for sname, new_eq in repaired_spec.state_equations.items():
        old_eq = original_spec.state_equations.get(sname)
        if old_eq != new_eq:
            eq_diff[sname] = (old_eq, new_eq)

    return ModelRepairProposal(
        proposal_id=proposal_id,
        hypothesis_id=hypothesis_id,
        original_model_id=original_spec.model_id,
        original_version=original_spec.version,
        repaired_spec=repaired_spec,
        parameter_changes=param_diff,
        equation_changes=eq_diff,
        causal_confidence=causal_confidence,
        requires_human_approval=True,
        certified_for_safety_critical_control=False,
    )
