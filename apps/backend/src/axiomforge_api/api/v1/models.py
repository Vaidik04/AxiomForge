"""Model definition, AST validation, versioning, and simulation preview endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from axiomforge_api.api.v1.projects import get_project_with_role
from axiomforge_api.core.config import get_settings
from axiomforge_api.core.security import get_current_user, record_audit_event
from axiomforge_api.core.telemetry import telemetry
from axiomforge_api.db.models import ModelDefinition, ModelVersion, User, WorkspaceRole
from axiomforge_api.db.session import get_db
from axiomforge_engine.simulation import ExcitationSpec, SimulationError, simulate_model
from axiomforge_engine.specs import ModelSpec
from axiomforge_engine.systems import SystemFamily, get_system_family

router = APIRouter(tags=["models"])


class ModelCreateRequest(BaseModel):
    name: str
    family: SystemFamily
    parameter_overrides: dict[str, float] = {}
    version: str = "1.0.0"


class SimulatePreviewRequest(BaseModel):
    excitation: ExcitationSpec
    t_span: tuple[float, float] = (0.0, 5.0)
    dt: float = 0.02
    seed: int = 42


@router.post("/projects/{project_id}/models", status_code=status.HTTP_201_CREATED)
def create_model(
    project_id: str,
    body: ModelCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    proj = get_project_with_role(
        db,
        project_id=project_id,
        user_id=current_user.id,
        allowed_roles={WorkspaceRole.OWNER, WorkspaceRole.ADMIN, WorkspaceRole.RESEARCHER},
    )
    sys_fam = get_system_family(body.family)
    spec = sys_fam.build_spec(
        parameter_overrides=body.parameter_overrides,
        model_id=body.name,
        version=body.version,
    )

    mdef = ModelDefinition(project_id=proj.id, name=body.name, family=body.family.value)
    db.add(mdef)
    db.flush()

    mver = ModelVersion(
        model_definition_id=mdef.id,
        version=body.version,
        spec_json=spec.model_dump(mode="json"),
        spec_sha256=spec.model_sha256(),
        is_active=True,
        created_by=current_user.id,
    )
    db.add(mver)
    db.flush()
    record_audit_event(
        db,
        workspace_id=proj.workspace_id,
        actor_user_id=current_user.id,
        action="model.created",
        resource_type="model_version",
        resource_id=mver.id,
    )
    db.commit()
    return {
        "model_definition_id": mdef.id,
        "model_version_id": mver.id,
        "version": mver.version,
        "spec_sha256": mver.spec_sha256,
        "spec": mver.spec_json,
    }


@router.get("/projects/{project_id}/models")
def list_project_models(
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
        db.query(ModelDefinition, ModelVersion)
        .join(ModelVersion, ModelVersion.model_definition_id == ModelDefinition.id)
        .filter(ModelDefinition.project_id == project_id)
        .order_by(ModelVersion.created_at.desc())
        .all()
    )
    return [
        {
            "model_definition_id": mdef.id,
            "model_version_id": mver.id,
            "name": mdef.name,
            "family": mdef.family,
            "version": mver.version,
            "spec_sha256": mver.spec_sha256,
            "is_active": mver.is_active,
        }
        for mdef, mver in rows
    ]


@router.post("/models/validate")
def validate_model_spec(spec: ModelSpec) -> dict[str, object]:
    return {"valid": True, "spec_sha256": spec.model_sha256()}


@router.post("/models/{model_version_id}/simulate")
def simulate_model_preview(
    model_version_id: str,
    body: SimulatePreviewRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    mver = db.get(ModelVersion, model_version_id)
    if mver is None:
        raise HTTPException(status_code=404, detail="ModelVersion not found.")
    mdef = db.get(ModelDefinition, mver.model_definition_id)
    assert mdef is not None
    get_project_with_role(
        db,
        project_id=mdef.project_id,
        user_id=current_user.id,
        allowed_roles=set(WorkspaceRole),
    )
    spec = ModelSpec.model_validate(mver.spec_json)
    settings = get_settings()
    duration = body.t_span[1] - body.t_span[0]
    if duration <= 0 or duration > settings.sim_max_duration_s:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Simulation duration ({duration:.2f}s) must be in "
                f"(0, {settings.sim_max_duration_s:.1f}s]."
            ),
        )
    if spec.solver_settings.max_nfev > settings.sim_max_solver_steps:
        raise HTTPException(
            status_code=422,
            detail=f"Solver step cap exceeds limit ({settings.sim_max_solver_steps}).",
        )
    try:
        res = simulate_model(
            spec,
            excitation=body.excitation,
            t_span=body.t_span,
            dt=body.dt,
            seed=body.seed,
        )
    except SimulationError as exc:
        telemetry.solver_failures_total += 1
        raise HTTPException(status_code=422, detail=f"Simulation failed: {exc}") from exc
    return {
        "time": res.time.tolist(),
        "position": res.position.tolist(),
        "velocity": res.velocity.tolist(),
        "model_derived_acceleration": res.model_derived_acceleration.tolist(),
        "input_force": res.input_force.tolist(),
        "provenance": res.provenance.model_dump(mode="json"),
    }
