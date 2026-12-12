"""Dataset upload, validation, traceable derived preprocessing, and signed downloads."""

from __future__ import annotations

import csv
import io

import numpy as np
import pyarrow as pa
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from pydantic import BaseModel
from sqlalchemy.orm import Session

from axiomforge_api.api.v1.projects import get_project_with_role
from axiomforge_api.core.config import get_settings
from axiomforge_api.core.security import (
    get_current_user,
    record_audit_event,
    verify_signed_token,
)
from axiomforge_api.db.models import Dataset, DatasetChannel, Project, User, WorkspaceRole
from axiomforge_api.db.session import get_db
from axiomforge_api.storage.object_store import ObjectStorage

router = APIRouter(tags=["datasets"])

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB cap for CSV/Parquet uploads


class DeriveDatasetRequest(BaseModel):
    name: str
    detrend_bias: bool = False
    clip_outliers_z: float | None = None


@router.post("/projects/{project_id}/datasets/upload", status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    project_id: str,
    name: str = Form(...),
    position_unit: str = Form("m"),
    input_unit: str = Form("N"),
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    proj = get_project_with_role(
        db,
        project_id=project_id,
        user_id=current_user.id,
        allowed_roles={WorkspaceRole.OWNER, WorkspaceRole.ADMIN, WorkspaceRole.RESEARCHER},
    )
    raw = await file.read()
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=422, detail="Upload is empty or exceeds 10 MB limit.")

    try:
        text_data = raw.decode("utf-8")
        reader = csv.DictReader(io.StringIO(text_data))
        rows = list(reader)
        if len(rows) < 10:
            raise ValueError("Dataset must contain at least 10 rows.")
        t_arr = np.array([float(r["time"]) for r in rows], dtype=float)
        u_arr = np.array([float(r["input"]) for r in rows], dtype=float)
        y_arr = np.array([float(r["position"]) for r in rows], dtype=float)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid CSV dataset: {exc}") from exc

    if not (
        np.all(np.isfinite(t_arr)) and np.all(np.isfinite(u_arr)) and np.all(np.isfinite(y_arr))
    ):
        raise HTTPException(status_code=422, detail="Dataset contains NaN or Inf values.")
    if np.any(np.diff(t_arr) <= 0.0):
        raise HTTPException(status_code=422, detail="Time column must be strictly increasing.")

    dt = float(np.median(np.diff(t_arr)))
    sampling_hz = 1.0 / dt
    diff2 = np.diff(y_arr, n=2)
    noise_est = float(np.median(np.abs(diff2)) / (0.6745 * np.sqrt(6.0)))

    table = pa.table(
        {
            "time": pa.array(t_arr, type=pa.float64()),
            "input": pa.array(u_arr, type=pa.float64()),
            "position": pa.array(y_arr, type=pa.float64()),
        }
    )
    storage = ObjectStorage(get_settings())
    key = f"workspaces/{proj.workspace_id}/projects/{proj.id}/{name}.parquet"
    checksum = storage.put_parquet(key, table)

    ds = Dataset(
        project_id=proj.id,
        name=name,
        storage_key=key,
        sha256_checksum=checksum,
        sampling_rate_hz=sampling_hz,
        row_count=len(t_arr),
        noise_estimate=noise_est,
        preprocessing_history=["raw_upload"],
        created_by=current_user.id,
    )
    db.add(ds)
    db.flush()

    for cname, role, unit in [
        ("time", "time", "s"),
        ("input", "input", input_unit),
        ("position", "position", position_unit),
    ]:
        db.add(DatasetChannel(dataset_id=ds.id, channel_name=cname, role=role, unit=unit))

    record_audit_event(
        db,
        workspace_id=proj.workspace_id,
        actor_user_id=current_user.id,
        action="dataset.uploaded",
        resource_type="dataset",
        resource_id=ds.id,
    )
    db.commit()
    return {
        "dataset_id": ds.id,
        "sha256_checksum": ds.sha256_checksum,
        "sampling_rate_hz": ds.sampling_rate_hz,
        "row_count": ds.row_count,
        "noise_estimate": ds.noise_estimate,
        "preprocessing_history": ds.preprocessing_history,
    }


@router.post("/datasets/{dataset_id}/derive", status_code=status.HTTP_201_CREATED)
def derive_dataset(
    dataset_id: str,
    body: DeriveDatasetRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    parent = db.get(Dataset, dataset_id)
    if parent is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    proj = get_project_with_role(
        db,
        project_id=parent.project_id,
        user_id=current_user.id,
        allowed_roles={WorkspaceRole.OWNER, WorkspaceRole.ADMIN, WorkspaceRole.RESEARCHER},
    )
    storage = ObjectStorage(get_settings())
    table = storage.get_parquet_table(parent.storage_key)
    t_arr = table["time"].to_numpy()
    u_arr = table["input"].to_numpy()
    y_arr = table["position"].to_numpy().copy()

    history = list(parent.preprocessing_history)
    if body.detrend_bias:
        y_arr = y_arr - float(np.mean(y_arr[: min(10, len(y_arr))]))
        history.append("detrend_initial_bias")
    if body.clip_outliers_z is not None:
        med = float(np.median(y_arr))
        mad = max(float(np.median(np.abs(y_arr - med))) / 0.6745, 1e-6)
        lo = med - body.clip_outliers_z * mad
        hi = med + body.clip_outliers_z * mad
        y_arr = np.clip(y_arr, lo, hi)
        history.append(f"clip_outliers_z={body.clip_outliers_z}")

    new_table = pa.table(
        {
            "time": pa.array(t_arr, type=pa.float64()),
            "input": pa.array(u_arr, type=pa.float64()),
            "position": pa.array(y_arr, type=pa.float64()),
        }
    )
    key = f"workspaces/{proj.workspace_id}/projects/{proj.id}/{body.name}.parquet"
    checksum = storage.put_parquet(key, new_table)

    derived = Dataset(
        project_id=proj.id,
        parent_dataset_id=parent.id,
        name=body.name,
        storage_key=key,
        sha256_checksum=checksum,
        sampling_rate_hz=parent.sampling_rate_hz,
        row_count=len(t_arr),
        noise_estimate=parent.noise_estimate,
        preprocessing_history=history,
        created_by=current_user.id,
    )
    db.add(derived)
    db.commit()
    return {
        "dataset_id": derived.id,
        "parent_dataset_id": parent.id,
        "preprocessing_history": derived.preprocessing_history,
        "sha256_checksum": derived.sha256_checksum,
    }


@router.get("/datasets/download")
def download_signed_dataset(token: str = Query(...)) -> Response:
    """Verify time-limited signed download token and stream Parquet bytes."""
    payload = verify_signed_token(token)
    key = str(payload.get("key", ""))
    if not key or ".." in key:
        raise HTTPException(status_code=400, detail="Invalid object key in download token.")
    try:
        raw = ObjectStorage(get_settings()).get_raw_bytes(key)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Dataset artifact not found.") from exc
    filename = key.rsplit("/", 1)[-1]
    return Response(
        content=raw,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/datasets/{dataset_id}/download-url")
def get_signed_download_url(
    dataset_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    proj = db.get(Project, ds.project_id)
    assert proj is not None
    get_project_with_role(
        db,
        project_id=proj.id,
        user_id=current_user.id,
        allowed_roles=set(WorkspaceRole),
    )
    url = ObjectStorage(get_settings()).create_signed_download_url(ds.storage_key)
    return {"signed_url": url}


@router.get("/projects/{project_id}/datasets")
def list_project_datasets(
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
        db.query(Dataset)
        .filter(Dataset.project_id == project_id)
        .order_by(Dataset.created_at.desc())
        .all()
    )
    return [
        {
            "dataset_id": d.id,
            "parent_dataset_id": d.parent_dataset_id,
            "name": d.name,
            "sampling_rate_hz": d.sampling_rate_hz,
            "row_count": d.row_count,
            "noise_estimate": d.noise_estimate,
            "sha256_checksum": d.sha256_checksum,
            "preprocessing_history": d.preprocessing_history,
        }
        for d in rows
    ]


@router.get("/datasets/{dataset_id}/preview")
def preview_dataset(
    dataset_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    get_project_with_role(
        db,
        project_id=ds.project_id,
        user_id=current_user.id,
        allowed_roles=set(WorkspaceRole),
    )
    table = ObjectStorage(get_settings()).get_parquet_table(ds.storage_key)
    return {
        "dataset_id": ds.id,
        "name": ds.name,
        "time": table["time"].to_numpy().tolist(),
        "input": table["input"].to_numpy().tolist(),
        "position": table["position"].to_numpy().tolist(),
    }
