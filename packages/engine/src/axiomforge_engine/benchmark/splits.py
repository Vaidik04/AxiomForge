"""Episode and parameter-configuration splitting with strict leakage verification."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class SplitName(StrEnum):
    """Canonical benchmark splits."""

    TRAIN = "train"
    CAL_CONFORMAL = "cal_conformal"
    VAL = "val"
    TEST_IN_DIST = "test_in_dist"
    TEST_HELDOUT_PARAMS = "test_heldout_params"
    TEST_OPEN_SET = "test_open_set"


class SplitLeakageError(RuntimeError):
    """Raised when episodes or held-out parameter configurations leak across splits."""


class BenchmarkEpisodeRecord(BaseModel):
    """Metadata record for a single AXIOM-DiagBench trajectory."""

    model_config = ConfigDict(frozen=True)

    episode_id: str
    model_id: str
    family: str
    parameter_config_hash: str
    parameter_config: dict[str, float]
    fault_id: str
    error_class: str
    ground_truth_hypothesis: str
    noise_std: float
    excitation_kind: str
    sampling_rate_hz: float
    seed: int
    split: SplitName
    parquet_path: str | None = None
    sha256_parquet: str | None = None


def verify_no_split_leakage(records: Sequence[BenchmarkEpisodeRecord]) -> None:
    """Assert zero episode overlap and zero held-out parameter config leakage across splits."""
    seen_episodes: dict[str, SplitName] = {}
    train_param_hashes: set[str] = set()
    heldout_param_hashes: set[str] = set()

    for rec in records:
        if rec.episode_id in seen_episodes and seen_episodes[rec.episode_id] != rec.split:
            raise SplitLeakageError(
                f"Episode '{rec.episode_id}' appears in both '{seen_episodes[rec.episode_id]}' "
                f"and '{rec.split}'."
            )
        seen_episodes[rec.episode_id] = rec.split

        if rec.split in {SplitName.TRAIN, SplitName.CAL_CONFORMAL, SplitName.VAL}:
            train_param_hashes.add(rec.parameter_config_hash)
        elif rec.split == SplitName.TEST_HELDOUT_PARAMS:
            heldout_param_hashes.add(rec.parameter_config_hash)

    overlap = train_param_hashes.intersection(heldout_param_hashes)
    if overlap:
        raise SplitLeakageError(
            f"Held-out parameter config hashes leaked into train/cal/val: {sorted(overlap)}"
        )
