"""Phase 8 acceptance tests for evaluation suite, baselines, ablations, and statistics."""

from pathlib import Path

from axiomforge_engine.simulation import ExcitationSpec, InputKind, simulate_model
from axiomforge_engine.systems import SystemFamily, get_system_family
from axiomforge_eval.ablations.runner import build_ablation_matrix
from axiomforge_eval.baselines.methods import baseline_sindy_sparse_physics
from axiomforge_eval.cli import run_reproducible_evaluation
from axiomforge_eval.external.adapters import load_csv_benchmark_trajectory
from axiomforge_eval.stats.testing import paired_significance_test


def test_paired_stats_and_ablation_matrix() -> None:
    matrix = build_ablation_matrix()
    assert len(matrix) == 7
    st = paired_significance_test("cost", [1.0, 1.2, 0.9, 1.1], [2.0, 2.3, 1.8, 2.1], seed=42)
    assert st.mean_diff < 0.0
    assert st.ci_95_diff[1] < 0.0


def test_sindy_baseline_and_external_adapter(tmp_path: Path) -> None:
    msd = get_system_family(SystemFamily.MASS_SPRING_DAMPER)
    spec = msd.build_spec()
    exc = ExcitationSpec(kind=InputKind.MULTI_SINE, amplitude=3.0, seed=5)
    sim = simulate_model(spec, excitation=exc, t_span=(0.0, 4.0), dt=0.01, seed=5)
    coeffs = baseline_sindy_sparse_physics(sim.time, sim.position, sim.input_force, mass=2.0)
    assert abs(coeffs["k"] - 8.0) < 0.5

    csv_file = tmp_path / "stuttgart_sample.csv"
    lines = ["time,input,output\n"]
    for t, u, y in zip(sim.time[:50], sim.input_force[:50], sim.position[:50], strict=True):
        lines.append(f"{t},{u},{y}\n")
    csv_file.write_text("".join(lines), encoding="utf-8")
    _, _, _, rep = load_csv_benchmark_trajectory(csv_file, dataset_name="Stuttgart-Sample")
    assert rep.n_samples == 50
    assert len(rep.domain_limitations) >= 1


def test_one_command_evaluation_reproduces_identical_json(tmp_path: Path) -> None:
    cfg = Path("configs/evaluation/paper_v1.yaml")
    out1 = tmp_path / "r1"
    out2 = tmp_path / "r2"
    run_reproducible_evaluation(cfg, out1)
    run_reproducible_evaluation(cfg, out2)
    import json

    d1 = json.loads((out1 / "summary.json").read_text())
    d2 = json.loads((out2 / "summary.json").read_text())
    assert len(d1) == len(d2) == 2
    for row1, row2 in zip(d1, d2, strict=True):
        assert row1["mean_runtime_s"] > 0.0
        assert row2["mean_runtime_s"] > 0.0
        row1.pop("mean_runtime_s")
        row2.pop("mean_runtime_s")
        assert row1 == row2
    assert (out1 / "accuracy_comparison.png").exists()
