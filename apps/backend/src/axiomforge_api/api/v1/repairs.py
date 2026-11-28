"""Model repair proposal, validation, and human-approval endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from axiomforge_api.api.v1.projects import get_project_with_role
from axiomforge_api.core.security import get_current_user, record_audit_event
from axiomforge_api.db.models import (
    Diagnosis,
    ModelDefinition,
    ModelRepair,
    ModelVersion,
    Project,
    User,
    WorkspaceRole,
)
from axiomforge_api.db.session import get_db
from axiomforge_engine.inference import CausalConfidence
from axiomforge_engine.repair import ApprovalStatus, build_repair_proposal
from axiomforge_engine.specs import ModelSpec
from axiomforge_engine.systems import SystemFamily, get_system_family

router = APIRouter(tags=["repairs"])


class CreateRepairRequest(BaseModel):
    hypothesis_code: str = "H2"
    parameter_overrides: dict[str, float] = {"Fc": 0.65}


class ReviewRepairRequest(BaseModel):
    approve: bool
    note: str = ""


@router.post("/diagnoses/{diagnosis_id}/repairs", status_code=status.HTTP_201_CREATED)
def create_repair_proposal(
    diagnosis_id: str,
    body: CreateRepairRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    diag = db.get(Diagnosis, diagnosis_id)
    if diag is None:
        raise HTTPException(status_code=404, detail="Diagnosis not found.")
    proj = get_project_with_role(
        db,
        project_id=diag.project_id,
        user_id=current_user.id,
        allowed_roles={WorkspaceRole.OWNER, WorkspaceRole.ADMIN, WorkspaceRole.RESEARCHER},
    )
    mver = db.get(ModelVersion, diag.model_version_id)
    assert mver is not None
    mdef = db.get(ModelDefinition, mver.model_definition_id)
    assert mdef is not None
    orig_spec = ModelSpec.model_validate(mver.spec_json)
    fam = SystemFamily(mdef.family)
    rep_spec = get_system_family(fam).build_spec(
        include_coulomb_friction=(body.hypothesis_code == "H2"),
        include_quadratic_drag=(body.hypothesis_code == "H3"),
        include_cubic_stiffness=(body.hypothesis_code == "H4"),
        include_actuator_lag=(body.hypothesis_code == "H5"),
        parameter_overrides=body.parameter_overrides,
        model_id=orig_spec.model_id,
        version=f"{orig_spec.version}-repair",
    )
    proposal = build_repair_proposal(
        f"repair_{diag.id[:8]}",
        original_spec=orig_spec,
        repaired_spec=rep_spec,
        hypothesis_id=body.hypothesis_code,
        causal_confidence=CausalConfidence(diag.causal_confidence),
    )

    row = ModelRepair(
        diagnosis_id=diag.id,
        base_model_version_id=mver.id,
        proposal_json=proposal.model_dump(mode="json"),
        approval_status=ApprovalStatus.PENDING_REVIEW.value,
    )
    db.add(row)
    db.flush()
    record_audit_event(
        db,
        workspace_id=proj.workspace_id,
        actor_user_id=current_user.id,
        action="repair.proposed",
        resource_type="model_repair",
        resource_id=row.id,
    )
    db.commit()
    return {
        "repair_id": row.id,
        "approval_status": row.approval_status,
        "requires_human_approval": True,
        "certified_for_safety_critical_control": False,
        "proposal": row.proposal_json,
    }


@router.post("/repairs/{repair_id}/review")
def review_repair_proposal(
    repair_id: str,
    body: ReviewRepairRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    row = db.get(ModelRepair, repair_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Repair proposal not found.")
    diag = db.get(Diagnosis, row.diagnosis_id)
    assert diag is not None
    proj = db.get(Project, diag.project_id)
    assert proj is not None

    # Only Owner, Admin, or Reviewer can approve/reject production model repairs
    get_project_with_role(
        db,
        project_id=proj.id,
        user_id=current_user.id,
        allowed_roles={WorkspaceRole.OWNER, WorkspaceRole.ADMIN, WorkspaceRole.REVIEWER},
    )

    row.approval_status = (
        ApprovalStatus.APPROVED.value if body.approve else ApprovalStatus.REJECTED.value
    )
    row.reviewed_by = current_user.id
    row.review_note = body.note
    record_audit_event(
        db,
        workspace_id=proj.workspace_id,
        actor_user_id=current_user.id,
        action="repair.reviewed",
        resource_type="model_repair",
        resource_id=row.id,
        details={"approved": body.approve, "note": body.note},
    )
    db.commit()
    return {
        "repair_id": row.id,
        "approval_status": row.approval_status,
        "reviewed_by": row.reviewed_by,
    }
