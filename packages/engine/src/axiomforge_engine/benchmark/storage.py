"""Deterministic Parquet trajectory writer and checksummed DatasetManifest."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict

from axiomforge_engine.provenance import canonical_sha256
from axiomforge_engine.simulation import SimulationResult


class DatasetManifest(BaseModel):
    """Checksummed scientific dataset manifest."""

    model_config = ConfigDict(frozen=True)

    dataset_id: str
    source: str
    time_units: str = "s"
    physical_units: dict[str, str]
    sampling_frequency_hz: float
    missing_value_policy: str = "reject_non_finite"
    noise_assumptions: str
    preprocessing_history: tuple[str, ...] = ("raw_simulation",)
    split: str
    ground_truth_diagnosis: dict[str, str]
    seed: int
    sha256_parquet: str
    sha256_manifest: str = ""


def write_trajectory_parquet(
    result: SimulationResult,
    output_path: Path,
    *,
    dataset_id: str,
    source: str,
    physical_units: dict[str, str],
    sampling_frequency_hz: float,
    noise_assumptions: str,
    split: str,
    ground_truth_diagnosis: dict[str, str],
) -> DatasetManifest:
    """Write a simulation trajectory deterministically to Parquet and return its manifest."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns: dict[str, pa.Array] = {
        "time": pa.array(result.time, type=pa.float64()),
        "position": pa.array(result.position, type=pa.float64()),
        "velocity": pa.array(result.velocity, type=pa.float64()),
        "model_derived_acceleration": pa.array(
            result.model_derived_acceleration, type=pa.float64()
        ),
        "measured_position": pa.array(result.measured_position, type=pa.float64()),
        "measured_velocity": pa.array(result.measured_velocity, type=pa.float64()),
        "input_force": pa.array(result.input_force, type=pa.float64()),
    }
    if result.measured_acceleration is not None:
        columns["measured_acceleration"] = pa.array(result.measured_acceleration, type=pa.float64())

    table = pa.table(columns)
    pq.write_table(table, output_path, compression="snappy")

    parquet_bytes = output_path.read_bytes()
    sha_pq = canonical_sha256(parquet_bytes.hex())

    base_manifest = DatasetManifest(
        dataset_id=dataset_id,
        source=source,
        physical_units=physical_units,
        sampling_frequency_hz=sampling_frequency_hz,
        noise_assumptions=noise_assumptions,
        split=split,
        ground_truth_diagnosis=ground_truth_diagnosis,
        seed=result.provenance.seed,
        sha256_parquet=sha_pq,
    )
    manifest_payload = json.dumps(
        base_manifest.model_dump(mode="json", exclude={"sha256_manifest"}),
        sort_keys=True,
        separators=(",", ":"),
    )
    return base_manifest.model_copy(update={"sha256_manifest": canonical_sha256(manifest_payload)})
