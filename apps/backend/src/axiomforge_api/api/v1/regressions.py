"""Regression case creation, execution, and async job management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from axiomforge_api.api.v1.projects import get_project_with_role
from axiomforge_api.core.security import get_current_user, require_workspace_role
from axiomforge_api.db.models import (
    AsyncJob,
    ModelDefinition,
    ModelVersion,
    RegressionCaseRow,
    User,
    WorkspaceRole,
)
from axiomforge_api.db.session import get_db
from axiomforge_engine.repair import RegressionCase, RegressionRunner
from axiomforge_engine.specs import ModelSpec

router = APIRouter(tags=["regressions", "jobs"])


class CreateRegressionRequest(BaseModel):
    case: RegressionCase


class RunRegressionRequest(BaseModel):
    nominal_model_version_id: str
    repaired_model_version_id: str


@router.post("/projects/{project_id}/regressions", status_code=status.HTTP_201_CREATED)
def create_regression_case(
    project_id: str,
    body: CreateRegressionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    proj = get_project_with_role(
        db,
        project_id=project_id,
        user_id=current_user.id,
        allowed_roles={WorkspaceRole.OWNER, WorkspaceRole.ADMIN, WorkspaceRole.RESEARCHER},
    )
    row = RegressionCaseRow(
        project_id=proj.id,
        case_code=body.case.case_id,
        case_spec_json=body.case.model_dump(mode="json"),
        status=body.case.status.value,
    )
    db.add(row)
    db.commit()
    return {"id": row.id, "case_code": row.case_code, "status": row.status}


@router.get("/projects/{project_id}/regressions")
def list_project_regressions(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict[str, object]]:
    get_project_with_role(
        db,
        project_id=project_id,
        user_id=current_user.id,
        allowed_roles=set(WorkspaceRole),
    )
    rows = (
        db.query(RegressionCaseRow)
        .filter(RegressionCaseRow.project_id == project_id)
        .order_by(RegressionCaseRow.created_at.desc())
        .all()
    )
    return [
        {
            "id": r.id,
            "case_code": r.case_code,
            "status": r.status,
            "last_result": r.last_result_json,
        }
        for r in rows
    ]


@router.post("/regressions/{regression_id}/run")
def run_regression_case(
    regression_id: str,
    body: RunRegressionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    row = db.get(RegressionCaseRow, regression_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Regression case not found.")
    get_project_with_role(
        db,
        project_id=row.project_id,
        user_id=current_user.id,
        allowed_roles={WorkspaceRole.OWNER, WorkspaceRole.ADMIN, WorkspaceRole.RESEARCHER},
    )
    nom_v = db.get(ModelVersion, body.nominal_model_version_id)
    rep_v = db.get(ModelVersion, body.repaired_model_version_id)
    if nom_v is None or rep_v is None:
        raise HTTPException(status_code=404, detail="ModelVersion not found.")
    _ = db.get(ModelDefinition, nom_v.model_definition_id)

    case = RegressionCase.model_validate(row.case_spec_json)
    nom_spec = ModelSpec.model_validate(nom_v.spec_json)
    rep_spec = ModelSpec.model_validate(rep_v.spec_json)

    res = RegressionRunner().run_case(case, nominal_spec=nom_spec, repaired_spec=rep_spec)
    row.status = res.new_status.value
    row.last_result_json = res.model_dump(mode="json")
    db.commit()
    return res.model_dump(mode="json")


@router.get("/jobs/{job_id}")
def get_job_status(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    job = db.get(AsyncJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    require_workspace_role(
        db,
        workspace_id=job.workspace_id,
        user_id=current_user.id,
        allowed_roles=set(WorkspaceRole),
    )
    return {
        "job_id": job.id,
        "job_type": job.job_type,
        "status": job.status,
        "progress_pct": job.progress_pct,
        "result": job.result_json,
        "error_message": job.error_message,
    }


@router.post("/jobs/{job_id}/cancel")
def cancel_job(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    job = db.get(AsyncJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    require_workspace_role(
        db,
        workspace_id=job.workspace_id,
        user_id=current_user.id,
        allowed_roles={WorkspaceRole.OWNER, WorkspaceRole.ADMIN, WorkspaceRole.RESEARCHER},
    )
    job.status = "cancelled"
    db.commit()
    return {"job_id": job.id, "status": job.status}


@router.websocket("/ws/jobs/{job_id}")
async def ws_job_updates(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    try:
        await websocket.send_json({"job_id": job_id, "status": "subscribed"})
        await websocket.close()
    except WebSocketDisconnect:
        return
