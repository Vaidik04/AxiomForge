"""Workspace management, RBAC memberships, and audit log endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session

from axiomforge_api.core.security import (
    get_current_user,
    record_audit_event,
    require_workspace_role,
)
from axiomforge_api.db.models import (
    AuditEvent,
    User,
    Workspace,
    WorkspaceMembership,
    WorkspaceRole,
)
from axiomforge_api.db.session import get_db

router = APIRouter(prefix="/workspaces", tags=["workspaces"])


class MembershipCreate(BaseModel):
    user_email: str
    role: WorkspaceRole


@router.get("")
def list_workspaces(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[dict[str, str]]:
    rows = (
        db.query(Workspace, WorkspaceMembership.role)
        .join(WorkspaceMembership, WorkspaceMembership.workspace_id == Workspace.id)
        .filter(WorkspaceMembership.user_id == current_user.id)
        .offset(offset)
        .limit(limit)
        .all()
    )
    return [{"id": ws.id, "name": ws.name, "slug": ws.slug, "role": role} for ws, role in rows]


@router.post("/{workspace_id}/members")
def add_member(
    workspace_id: str,
    body: MembershipCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    require_workspace_role(
        db,
        workspace_id=workspace_id,
        user_id=current_user.id,
        allowed_roles={WorkspaceRole.OWNER, WorkspaceRole.ADMIN},
    )
    target = db.query(User).filter(User.email == body.user_email.lower()).first()
    if target is None:
        raise HTTPException(status_code=404, detail="Target user not found.")

    mem = WorkspaceMembership(workspace_id=workspace_id, user_id=target.id, role=body.role.value)
    db.add(mem)
    record_audit_event(
        db,
        workspace_id=workspace_id,
        actor_user_id=current_user.id,
        action="workspace.member_added",
        resource_type="user",
        resource_id=target.id,
        details={"role": body.role.value},
    )
    db.commit()
    return {"membership_id": mem.id, "role": mem.role}


@router.get("/{workspace_id}/audit-logs")
def list_audit_logs(
    workspace_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    limit: int = Query(default=50, ge=1, le=200),
) -> list[dict[str, object]]:
    require_workspace_role(
        db,
        workspace_id=workspace_id,
        user_id=current_user.id,
        allowed_roles={WorkspaceRole.OWNER, WorkspaceRole.ADMIN, WorkspaceRole.REVIEWER},
    )
    events = (
        db.query(AuditEvent)
        .filter(AuditEvent.workspace_id == workspace_id)
        .order_by(AuditEvent.created_at.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": e.id,
            "action": e.action,
            "resource_type": e.resource_type,
            "resource_id": e.resource_id,
            "actor_user_id": e.actor_user_id,
            "details": e.details_json,
            "created_at": e.created_at.isoformat(),
        }
        for e in events
    ]
