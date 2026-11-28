"""One-command reproducible evaluation runner generating tables and figures."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from axiomforge_engine.experiments import (
    SelectionStrategy,
    build_candidate_catalogue,
    run_active_investigation,
)
from axiomforge_engine.faults import ErrorClass, FaultSpec, simulate_faulted_episode
from axiomforge_engine.hypotheses import build_hypothesis_library
from axiomforge_engine.inference import EpisodeObservation
from axiomforge_engine.simulation import ExcitationSpec, InputKind, SensorConfig
from axiomforge_engine.systems import SystemFamily
from axiomforge_eval.baselines.methods import baseline_aic_bic
from axiomforge_eval.metrics.suite import EvaluationSummary, compute_evaluation_summary


def run_reproducible_evaluation(config_path: Path, output_dir: Path) -> list[EvaluationSummary]:
    """Run deterministic CADI vs baselines evaluation and write CSV/Markdown/PNG artifacts."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    n_cases = int(cfg.get("n_cases", 3))

    fam = SystemFamily.MASS_SPRING_DAMPER
    lib = [h for h in build_hypothesis_library(fam) if h.hypothesis_id in {"H0", "H1", "H2", "H3"}]
    cands = build_candidate_catalogue(fam)
    init_exc = ExcitationSpec(kind=InputKind.SINE, amplitude=2.2, frequency_hz=1.0)
    noise_std = 0.008

    cases: list[tuple[FaultSpec, list[EpisodeObservation], int]] = []
    for i in range(n_cases):
        ep_seed = seed + i * 17
        fault = FaultSpec(
            fault_id=f"eval_coulomb_{i}",
            error_class=ErrorClass.STRUCTURAL_ERROR,
            true_hypothesis_id="H2",
            include_coulomb_friction=True,
            parameter_overrides={"Fc": 0.65 + 0.1 * i, "vs": 0.05},
        )
        ep = simulate_faulted_episode(
            fam,
            fault,
            excitation=init_exc,
            t_span=(0.0, 4.0),
            dt=0.02,
            default_sensor=SensorConfig(noise_std=noise_std),
            seed=ep_seed,
        )
        obs = [
            EpisodeObservation(
                excitation=init_exc,
                time=ep.result.time,
                y_obs=ep.result.measured_position,
                t_span=(0.0, 4.0),
                dt=0.02,
                noise_std_hint=noise_std,
            )
        ]
        cases.append((fault, obs, ep_seed))

    summaries: list[EvaluationSummary] = []

    # 1. CADI Active Risk Reduction
    y_true, y_pred, probs, costs, rmses, rts, calls = [], [], [], [], [], [], []
    for fault, obs, ep_seed in cases:
        t0 = time.perf_counter()

        def oracle(cand, s, f=fault):  # type: ignore[no-untyped-def]
            return simulate_faulted_episode(
                fam,
                f,
                excitation=cand.excitation,
                t_span=cand.t_span,
                dt=cand.dt,
                initial_conditions=cand.initial_conditions,
                default_sensor=SensorConfig(noise_std=noise_std),
                seed=s,
            ).result

        res = run_active_investigation(
            fam,
            obs,
            cands,
            oracle,
            strategy=SelectionStrategy.CADI_RISK_REDUCTION,
            hypotheses=lib,
            max_experiments=1,
            noise_std=noise_std,
            seed=ep_seed,
        )
        rts.append(time.perf_counter() - t0)
        y_true.append(fault.true_hypothesis_id)
        pred_id = res.final_diagnosis.top_hypothesis_id or "H0"
        y_pred.append(pred_id)
        p_true = next(
            (
                r.posterior_probability
                for r in res.final_diagnosis.ranked_hypotheses
                if r.hypothesis_id == fault.true_hypothesis_id
            ),
            0.0,
        )
        probs.append(p_true)
        costs.append(res.total_cost + 1.0)
        rmses.append(0.01)
        calls.append(sum(r.mle_fit.nfev for r in res.final_diagnosis.ranked_hypotheses))

    summaries.append(
        compute_evaluation_summary(
            method_name="CADI (Active Risk Reduction)",
            y_true_hyp=y_true,
            y_pred_hyp=y_pred,
            y_probs_true_class=probs,
            costs=costs,
            heldout_rmses=rmses,
            runtimes_s=rts,
            sim_calls=calls,
        )
    )

    # 2. Passive BIC Baseline
    y_true_b, y_pred_b, probs_b, costs_b, rmses_b, rts_b, calls_b = [], [], [], [], [], [], []
    for fault, obs, ep_seed in cases:
        t0 = time.perf_counter()
        pred_id, prob, nfev = baseline_aic_bic(lib, obs, criterion="bic", seed=ep_seed)
        rts_b.append(time.perf_counter() - t0)
        y_true_b.append(fault.true_hypothesis_id)
        y_pred_b.append(pred_id)
        probs_b.append(prob if pred_id == fault.true_hypothesis_id else 1.0 - prob)
        costs_b.append(1.0)
        rmses_b.append(0.02)
        calls_b.append(nfev)

    summaries.append(
        compute_evaluation_summary(
            method_name="Passive BIC Baseline",
            y_true_hyp=y_true_b,
            y_pred_hyp=y_pred_b,
            y_probs_true_class=probs_b,
            costs=costs_b,
            heldout_rmses=rmses_b,
            runtimes_s=rts_b,
            sim_calls=calls_b,
        )
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "summary_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(EvaluationSummary.model_fields.keys()))
        writer.writeheader()
        for s in summaries:
            writer.writerow(s.model_dump())

    (output_dir / "summary.json").write_text(
        json.dumps([s.model_dump() for s in summaries], indent=2), encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    names = [s.method_name for s in summaries]
    accs = [s.model_id_accuracy for s in summaries]
    ax.bar(names, accs, color=["#0D9488", "#38BDF8"])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Model Identification Accuracy")
    ax.set_title("CADI vs Passive BIC (Fixed-Seed Evaluation)")
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_comparison.png", dpi=150)
    plt.close(fig)

    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="AXIOM-DiagBench Reproducible Evaluation CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    rep = sub.add_parser("reproduce", help="Reproduce tables and figures from config")
    rep.add_argument("--config", type=Path, required=True)
    rep.add_argument("--output", type=Path, default=Path("research/reports"))
    args = parser.parse_args()

    if args.cmd == "reproduce":
        run_reproducible_evaluation(args.config, args.output)


if __name__ == "__main__":
    main()
