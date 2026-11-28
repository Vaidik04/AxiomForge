"""Workspace-scoped project endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from axiomforge_api.core.security import (
    get_current_user,
    record_audit_event,
    require_workspace_role,
)
from axiomforge_api.db.models import Project, User, WorkspaceRole
from axiomforge_api.db.session import get_db
from axiomforge_engine.systems import SystemFamily

router = APIRouter(tags=["projects"])


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    system_family: SystemFamily
    description: str = ""


@router.post("/workspaces/{workspace_id}/projects", status_code=status.HTTP_201_CREATED)
def create_project(
    workspace_id: str,
    body: ProjectCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    require_workspace_role(
        db,
        workspace_id=workspace_id,
        user_id=current_user.id,
        allowed_roles={WorkspaceRole.OWNER, WorkspaceRole.ADMIN, WorkspaceRole.RESEARCHER},
    )
    proj = Project(
        workspace_id=workspace_id,
        name=body.name,
        system_family=body.system_family.value,
        description=body.description,
        created_by=current_user.id,
    )
    db.add(proj)
    db.flush()
    record_audit_event(
        db,
        workspace_id=workspace_id,
        actor_user_id=current_user.id,
        action="project.created",
        resource_type="project",
        resource_id=proj.id,
    )
    db.commit()
    return {
        "id": proj.id,
        "workspace_id": proj.workspace_id,
        "name": proj.name,
        "system_family": proj.system_family,
        "description": proj.description,
    }


@router.get("/workspaces/{workspace_id}/projects")
def list_projects(
    workspace_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[dict[str, object]]:
    require_workspace_role(
        db,
        workspace_id=workspace_id,
        user_id=current_user.id,
        allowed_roles=set(WorkspaceRole),
    )
    projs = (
        db.query(Project)
        .filter(Project.workspace_id == workspace_id)
        .offset(offset)
        .limit(limit)
        .all()
    )
    return [
        {
            "id": p.id,
            "workspace_id": p.workspace_id,
            "name": p.name,
            "system_family": p.system_family,
            "description": p.description,
        }
        for p in projs
    ]


def get_project_with_role(
    db: Session, *, project_id: str, user_id: str, allowed_roles: set[WorkspaceRole]
) -> Project:
    proj = db.get(Project, project_id)
    if proj is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    require_workspace_role(
        db, workspace_id=proj.workspace_id, user_id=user_id, allowed_roles=allowed_roles
    )
    return proj
