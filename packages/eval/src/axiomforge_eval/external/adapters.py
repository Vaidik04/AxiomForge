"""External benchmark dataset adapters with explicit domain-limitation reporting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict


class ExternalDatasetReport(BaseModel):
    """Imported external trajectory metadata and explicit domain limitations."""

    model_config = ConfigDict(frozen=True)

    dataset_name: str
    n_samples: int
    sampling_hz: float
    time_span_s: tuple[float, float]
    domain_limitations: tuple[str, ...]


def load_csv_benchmark_trajectory(
    csv_path: Path,
    *,
    dataset_name: str,
    time_col: int = 0,
    input_col: int = 1,
    output_col: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ExternalDatasetReport]:
    """Load a CSV external dataset (NonlinearBenchmark / Stuttgart coupled MSD) safely."""
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    if data.ndim != 2 or data.shape[1] <= max(time_col, input_col, output_col):
        raise ValueError(f"Invalid CSV shape {data.shape} in {csv_path}.")
    t = np.asarray(data[:, time_col], dtype=float)
    u = np.asarray(data[:, input_col], dtype=float)
    y = np.asarray(data[:, output_col], dtype=float)
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(u)) and np.all(np.isfinite(y))):
        raise ValueError("External dataset contains NaN or Inf values.")

    dt = float(np.median(np.diff(t)))
    limitations = (
        "Single-DOF grammar assumption: multi-body coupling in Stuttgart/Silverbox rigs "
        "may trigger open-set H7 (UNKNOWN) rather than a single-DOF structural patch.",
        "Real-world physical fault accuracy is not claimed without independent rig verification.",
    )
    report = ExternalDatasetReport(
        dataset_name=dataset_name,
        n_samples=len(t),
        sampling_hz=1.0 / max(dt, 1e-9),
        time_span_s=(float(t[0]), float(t[-1])),
        domain_limitations=limitations,
    )
    return t, u, y, report
