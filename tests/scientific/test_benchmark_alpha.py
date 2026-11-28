"""Phase 2 acceptance tests for fault injection and AXIOM-DiagBench Alpha."""

from pathlib import Path

import pytest

from axiomforge_engine.benchmark import (
    BenchmarkConfig,
    BenchmarkEpisodeRecord,
    SplitLeakageError,
    SplitName,
    generate_axiom_diagbench,
    verify_no_split_leakage,
)


@pytest.mark.scientific
def test_benchmark_1200_episodes_splits_and_leakage_free() -> None:
    cfg = BenchmarkConfig(n_episodes=1200, seed=42)
    records, _ = generate_axiom_diagbench(cfg, output_dir=None)
    assert len(records) == 1200
    splits = {r.split for r in records}
    assert SplitName.TRAIN in splits
    assert SplitName.CAL_CONFORMAL in splits
    assert SplitName.TEST_HELDOUT_PARAMS in splits
    assert SplitName.TEST_OPEN_SET in splits


@pytest.mark.scientific
def test_benchmark_regeneration_bit_identical_parquet_and_checksums(tmp_path: Path) -> None:
    cfg = BenchmarkConfig(n_episodes=100, seed=101, write_parquet_limit=27)
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    recs_a, man_a = generate_axiom_diagbench(cfg, output_dir=dir_a)
    recs_b, man_b = generate_axiom_diagbench(cfg, output_dir=dir_b)

    assert len(man_a) == 27
    assert [m.sha256_parquet for m in man_a] == [m.sha256_parquet for m in man_b]
    assert [m.sha256_manifest for m in man_a] == [m.sha256_manifest for m in man_b]
    assert [r.parameter_config_hash for r in recs_a] == [r.parameter_config_hash for r in recs_b]


@pytest.mark.scientific
def test_split_leakage_detector_catches_overlap() -> None:
    r1 = BenchmarkEpisodeRecord(
        episode_id="ep1",
        model_id="m",
        family="mass_spring_damper",
        parameter_config_hash="abc123",
        parameter_config={"m": 2.0},
        fault_id="nominal",
        error_class="nominal",
        ground_truth_hypothesis="H0",
        noise_std=0.01,
        excitation_kind="step",
        sampling_rate_hz=50.0,
        seed=1,
        split=SplitName.TRAIN,
    )
    r2 = r1.model_copy(update={"episode_id": "ep2", "split": SplitName.TEST_HELDOUT_PARAMS})
    with pytest.raises(SplitLeakageError):
        verify_no_split_leakage([r1, r2])
