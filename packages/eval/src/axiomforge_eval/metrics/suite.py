"""Evaluation metrics suite for AXIOM-DiagBench."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score


class EvaluationSummary(BaseModel):
    """Complete quantitative evaluation metrics for a diagnostic method."""

    model_config = ConfigDict(frozen=True)

    method_name: str
    n_episodes: int
    macro_f1: float
    balanced_accuracy: float
    model_id_accuracy: float
    parameter_rmse: float | None
    posterior_interval_coverage: float | None
    brier_score: float
    log_score: float
    unknown_far: float | None
    unknown_auroc: float | None
    mean_cost_to_correct_diagnosis: float
    mean_heldout_rmse: float
    mean_runtime_s: float
    mean_sim_calls: float


def compute_evaluation_summary(
    *,
    method_name: str,
    y_true_hyp: list[str],
    y_pred_hyp: list[str],
    y_probs_true_class: list[float],
    costs: list[float],
    heldout_rmses: list[float],
    runtimes_s: list[float],
    sim_calls: list[int],
    param_errors: list[float] | None = None,
    interval_covered: list[bool] | None = None,
    unknown_labels: list[int] | None = None,
    unknown_scores: list[float] | None = None,
    unknown_pred_accepted: list[bool] | None = None,
) -> EvaluationSummary:
    """Compute all mandated AXIOM-DiagBench metrics."""
    n = len(y_true_hyp)
    if n == 0:
        raise ValueError("Cannot compute evaluation summary on empty predictions.")

    macro_f1 = float(f1_score(y_true_hyp, y_pred_hyp, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true_hyp, y_pred_hyp))
    acc = float(np.mean([t == p for t, p in zip(y_true_hyp, y_pred_hyp, strict=True)]))

    probs = np.clip(np.asarray(y_probs_true_class, dtype=float), 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((1.0 - probs) ** 2))
    log_sc = float(np.mean(-np.log(probs)))

    correct_costs = [c for t, p, c in zip(y_true_hyp, y_pred_hyp, costs, strict=True) if t == p]
    mean_cost_correct = float(np.mean(correct_costs)) if correct_costs else float("inf")

    unk_far: float | None = None
    unk_auroc: float | None = None
    if unknown_pred_accepted is not None and len(unknown_pred_accepted) > 0:
        unk_far = float(np.mean(unknown_pred_accepted))
    if unknown_labels is not None and unknown_scores is not None and len(set(unknown_labels)) == 2:
        unk_auroc = float(roc_auc_score(unknown_labels, unknown_scores))

    return EvaluationSummary(
        method_name=method_name,
        n_episodes=n,
        macro_f1=macro_f1,
        balanced_accuracy=bal_acc,
        model_id_accuracy=acc,
        parameter_rmse=float(np.sqrt(np.mean(np.square(param_errors)))) if param_errors else None,
        posterior_interval_coverage=(
            float(np.mean(interval_covered)) if interval_covered else None
        ),
        brier_score=brier,
        log_score=log_sc,
        unknown_far=unk_far,
        unknown_auroc=unk_auroc,
        mean_cost_to_correct_diagnosis=mean_cost_correct,
        mean_heldout_rmse=float(np.mean(heldout_rmses)),
        mean_runtime_s=float(np.mean(runtimes_s)),
        mean_sim_calls=float(np.mean(sim_calls)),
    )
