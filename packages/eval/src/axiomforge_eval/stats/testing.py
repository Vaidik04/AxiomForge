"""Paired statistical significance tests and bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy import stats


class PairedComparisonStats(BaseModel):
    """Paired statistical comparison across identical benchmark seeds."""

    model_config = ConfigDict(frozen=True)

    metric_name: str
    n_pairs: int
    mean_a: float
    mean_b: float
    mean_diff: float
    ci_95_diff: tuple[float, float]
    paired_t_pvalue: float
    wilcoxon_pvalue: float


def paired_significance_test(
    metric_name: str,
    scores_a: list[float],
    scores_b: list[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> PairedComparisonStats:
    """Compute paired t-test, Wilcoxon signed-rank test, and bootstrap 95% CI."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.shape != b.shape or len(a) < 2:
        raise ValueError("scores_a and scores_b must have equal length >= 2.")

    diff = a - b
    t_res = stats.ttest_rel(a, b)
    t_p = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0

    if np.allclose(diff, 0.0):
        w_p = 1.0
    else:
        w_res = stats.wilcoxon(a, b, zero_method="wilcox")
        w_p = float(w_res.pvalue) if np.isfinite(w_res.pvalue) else 1.0

    rng = np.random.default_rng(np.random.SeedSequence(seed))
    boot_means = np.empty(n_bootstrap, dtype=float)
    n = len(diff)
    for i in range(n_bootstrap):
        idxs = rng.integers(0, n, size=n)
        boot_means[i] = float(np.mean(diff[idxs]))
    lo, hi = np.percentile(boot_means, [2.5, 97.5])

    return PairedComparisonStats(
        metric_name=metric_name,
        n_pairs=n,
        mean_a=float(np.mean(a)),
        mean_b=float(np.mean(b)),
        mean_diff=float(np.mean(diff)),
        ci_95_diff=(float(lo), float(hi)),
        paired_t_pvalue=t_p,
        wilcoxon_pvalue=w_p,
    )
