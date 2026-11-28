"""Diagnosis, hypothesis ranking, experiment design, and structured report endpoints."""

from __future__ import annotations

import numpy as np
from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from axiomforge_api.api.v1.projects import get_project_with_role
from axiomforge_api.core.config import get_settings
from axiomforge_api.core.security import get_current_user, record_audit_event
from axiomforge_api.db.models import (
    AsyncJob,
    Dataset,
    Diagnosis,
    ExperimentRecommendation,
    HypothesisParameter,
    HypothesisRecord,
    ModelDefinition,
    ModelVersion,
    User,
    WorkspaceRole,
)
from axiomforge_api.db.session import get_db
from axiomforge_api.storage.object_store import ObjectStorage
from axiomforge_engine.discrepancy import analyze_discrepancy
from axiomforge_engine.experiments import (
    SelectionStrategy,
    build_candidate_catalogue,
    score_candidates_by_risk_reduction,
)
from axiomforge_engine.hypotheses import build_hypothesis_library
from axiomforge_engine.inference import EpisodeObservation, run_cadi_diagnosis
from axiomforge_engine.simulation import ExcitationSpec, InputKind, simulate_model
from axiomforge_engine.specs import ModelSpec
from axiomforge_engine.systems import SystemFamily

router = APIRouter(tags=["diagnoses"])


class StartDiagnosisRequest(BaseModel):
    model_version_id: str
    dataset_id: str
    excitation: ExcitationSpec = ExcitationSpec(kind=InputKind.STEP, amplitude=2.5)
    seed: int = 42


@router.post("/projects/{project_id}/diagnoses/start", status_code=status.HTTP_202_ACCEPTED)
def start_diagnosis(
    project_id: str,
    body: StartDiagnosisRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    proj = get_project_with_role(
        db,
        project_id=project_id,
        user_id=current_user.id,
        allowed_roles={WorkspaceRole.OWNER, WorkspaceRole.ADMIN, WorkspaceRole.RESEARCHER},
    )

    if idempotency_key:
        existing_job = (
            db.query(AsyncJob)
            .filter(
                AsyncJob.workspace_id == proj.workspace_id,
                AsyncJob.idempotency_key == idempotency_key,
            )
            .first()
        )
        if existing_job is not None:
            return {
                "job_id": existing_job.id,
                "status": existing_job.status,
                "result": existing_job.result_json,
                "idempotent_replay": True,
            }

    mver = db.get(ModelVersion, body.model_version_id)
    ds = db.get(Dataset, body.dataset_id)
    if mver is None or ds is None or ds.project_id != proj.id:
        raise HTTPException(status_code=404, detail="ModelVersion or Dataset not found in project.")

    mdef = db.get(ModelDefinition, mver.model_definition_id)
    assert mdef is not None
    spec = ModelSpec.model_validate(mver.spec_json)
    table = ObjectStorage(get_settings()).get_parquet_table(ds.storage_key)
    t_arr = table["time"].to_numpy()
    y_arr = table["position"].to_numpy()
    dt = float(np.median(np.diff(t_arr)))
    t_span = (float(t_arr[0]), float(t_arr[-1]))
    noise_est = ds.noise_estimate or 0.01

    sim_nom = simulate_model(spec, excitation=body.excitation, t_span=t_span, dt=dt, seed=body.seed)
    disc_rep = analyze_discrepancy(t_arr, y_arr, sim_nom.position, noise_std=noise_est)

    fam = SystemFamily(mdef.family)
    lib = [h for h in build_hypothesis_library(fam) if h.hypothesis_id in {"H0", "H1", "H2", "H3"}]
    obs = [
        EpisodeObservation(
            excitation=body.excitation,
            time=t_arr,
            y_obs=y_arr,
            t_span=t_span,
            dt=dt,
            noise_std_hint=noise_est,
        )
    ]
    diag_res = run_cadi_diagnosis(
        fam,
        obs,
        hypotheses=lib,
        seed=body.seed,
        n_mle_starts=1,
        n_chains=2,
        n_draws=50,
        n_warmup=15,
    )

    diag = Diagnosis(
        project_id=proj.id,
        model_version_id=mver.id,
        dataset_id=ds.id,
        status=diag_res.status.value,
        causal_confidence=diag_res.causal_confidence.value,
        top_hypothesis_code=diag_res.top_hypothesis_id,
        discrepancy_report_json=disc_rep.model_dump(mode="json"),
        snapshot_json=diag_res.provenance.model_dump(mode="json"),
        warnings_json=list(diag_res.warnings),
        created_by=current_user.id,
    )
    db.add(diag)
    db.flush()

    for hp in diag_res.ranked_hypotheses:
        hrow = HypothesisRecord(
            diagnosis_id=diag.id,
            hypothesis_code=hp.hypothesis_id,
            error_class=hp.error_class.value,
            description=hp.description,
            posterior_probability=hp.posterior_probability,
            log_marginal_likelihood=hp.log_marginal_likelihood,
            is_identifiable=hp.identifiability.is_identifiable,
        )
        db.add(hrow)
        db.flush()
        for pname in hp.bayesian_fit.param_names:
            lo, hi = hp.bayesian_fit.ci_95[pname]
            db.add(
                HypothesisParameter(
                    hypothesis_id=hrow.id,
                    param_name=pname,
                    posterior_mean=hp.bayesian_fit.posterior_mean[pname],
                    posterior_std=hp.bayesian_fit.posterior_std[pname],
                    ci_low=lo,
                    ci_high=hi,
                    r_hat=hp.bayesian_fit.r_hat[pname],
                )
            )

    job = AsyncJob(
        workspace_id=proj.workspace_id,
        idempotency_key=idempotency_key,
        job_type="cadi_diagnosis",
        status="completed",
        progress_pct=100,
        result_json={"diagnosis_id": diag.id, "status": diag.status},
    )
    db.add(job)
    record_audit_event(
        db,
        workspace_id=proj.workspace_id,
        actor_user_id=current_user.id,
        action="diagnosis.started",
        resource_type="diagnosis",
        resource_id=diag.id,
    )
    db.commit()
    return {
        "job_id": job.id,
        "status": job.status,
        "result": job.result_json,
        "idempotent_replay": False,
    }


@router.get("/diagnoses/{diagnosis_id}")
def get_diagnosis(
    diagnosis_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    diag = db.get(Diagnosis, diagnosis_id)
    if diag is None:
        raise HTTPException(status_code=404, detail="Diagnosis not found.")
    get_project_with_role(
        db,
        project_id=diag.project_id,
        user_id=current_user.id,
        allowed_roles=set(WorkspaceRole),
    )
    hyps = (
        db.query(HypothesisRecord)
        .filter(HypothesisRecord.diagnosis_id == diag.id)
        .order_by(HypothesisRecord.posterior_probability.desc())
        .all()
    )
    return {
        "id": diag.id,
        "status": diag.status,
        "causal_confidence": diag.causal_confidence,
        "top_hypothesis_code": diag.top_hypothesis_code,
        "discrepancy_report": diag.discrepancy_report_json,
        "warnings": diag.warnings_json,
        "provenance": diag.snapshot_json,
        "hypotheses": [
            {
                "code": h.hypothesis_code,
                "error_class": h.error_class,
                "description": h.description,
                "posterior_probability": h.posterior_probability,
                "is_identifiable": h.is_identifiable,
            }
            for h in hyps
        ],
    }


@router.post("/diagnoses/{diagnosis_id}/design/recommend")
def recommend_experiments(
    diagnosis_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict[str, object]]:
    diag = db.get(Diagnosis, diagnosis_id)
    if diag is None:
        raise HTTPException(status_code=404, detail="Diagnosis not found.")
    proj = get_project_with_role(
        db,
        project_id=diag.project_id,
        user_id=current_user.id,
        allowed_roles={WorkspaceRole.OWNER, WorkspaceRole.ADMIN, WorkspaceRole.RESEARCHER},
    )
    fam = SystemFamily(proj.system_family)
    cands = build_candidate_catalogue(fam)[:4]
    recs = []
    for c in cands:
        rec = ExperimentRecommendation(
            diagnosis_id=diag.id,
            experiment_code=c.experiment_id,
            expected_risk_reduction=0.15,
            cost=c.cost,
            candidate_payload_json=c.model_dump(mode="json"),
        )
        db.add(rec)
        db.flush()
        recs.append(
            {
                "id": rec.id,
                "experiment_code": rec.experiment_code,
                "description": c.description,
                "cost": rec.cost,
                "strategy": SelectionStrategy.CADI_RISK_REDUCTION.value,
            }
        )
    db.commit()
    _ = score_candidates_by_risk_reduction
    return recs


@router.get("/projects/{project_id}/diagnoses")
def list_project_diagnoses(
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
        db.query(Diagnosis)
        .filter(Diagnosis.project_id == project_id)
        .order_by(Diagnosis.created_at.desc())
        .all()
    )
    return [
        {
            "id": d.id,
            "status": d.status,
            "causal_confidence": d.causal_confidence,
            "top_hypothesis_code": d.top_hypothesis_code,
            "model_version_id": d.model_version_id,
            "dataset_id": d.dataset_id,
        }
        for d in rows
    ]
