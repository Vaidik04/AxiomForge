"""Trajectory-level split-conformal model adequacy testing and open-set rejection.

Exchangeability assumption:
    Calibration episodes and test episodes are assumed exchangeable within the
    calibrated (system_family, excitation_regime, noise_regime) distribution.
    When operating conditions shift outside the calibrated excitation envelope,
    an explicit shift warning is emitted because finite-sample coverage guarantees
    no longer strictly hold.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, ConfigDict


class AdequacyEvaluation(BaseModel):
    """Result of evaluating candidate hypotheses against the conformal adequacy gate."""

    model_config = ConfigDict(frozen=True)

    alpha: float
    threshold_q: float
    scores_by_hypothesis: dict[str, float]
    p_values_by_hypothesis: dict[str, float]
    adequate_hypotheses: tuple[str, ...]
    open_set_unknown: bool
    message: str
    exchangeability_shift_warning: str | None = None


def compute_trajectory_nonconformity(
    y_obs: np.ndarray,
    y_pred: np.ndarray,
    *,
    noise_std: float = 0.01,
) -> float:
    """Compute scalar trajectory nonconformity score combining standardized RMS & drift."""
    sigma = max(noise_std, 1e-6)
    z = (np.asarray(y_obs, dtype=float) - np.asarray(y_pred, dtype=float)) / sigma
    z_rms = float(np.sqrt(np.mean(z**2)))

    # Windowed mean residual norm captures structured unmodeled dynamics vs iid noise
    win = max(5, min(20, len(z) // 6))
    if len(z) >= win:
        kernel = np.ones(win, dtype=float) / win
        win_means = np.convolve(z, kernel, mode="valid")
        max_win = float(np.max(np.abs(win_means))) * math.sqrt(win)
    else:
        max_win = z_rms

    return float(0.6 * z_rms + 0.4 * max_win)


class ConformalAdequacyGate:
    """Split-conformal trajectory adequacy calibrator and open-set detector."""

    def __init__(
        self,
        calibration_scores: np.ndarray,
        *,
        alpha: float = 0.05,
        cal_amplitude_range: tuple[float, float] = (0.5, 6.0),
    ) -> None:
        if len(calibration_scores) < 10:
            raise ValueError("At least 10 independent calibration episodes are required.")
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1).")

        self.alpha = float(alpha)
        self.calibration_scores = np.sort(np.asarray(calibration_scores, dtype=float))
        self.cal_amplitude_range = cal_amplitude_range
        n = len(self.calibration_scores)
        q_level = min(math.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
        self.threshold_q = float(np.quantile(self.calibration_scores, q_level, method="higher"))

    def p_value(self, score: float) -> float:
        """Compute smoothed/exact split-conformal p-value."""
        n = len(self.calibration_scores)
        exceed = int(np.sum(self.calibration_scores >= score))
        return float((1 + exceed) / (n + 1))

    def evaluate(
        self,
        scores_by_hypothesis: dict[str, float],
        *,
        test_amplitude: float | None = None,
    ) -> AdequacyEvaluation:
        """Evaluate whether any candidate hypothesis adequately explains the trajectory."""
        p_vals = {hid: self.p_value(sc) for hid, sc in scores_by_hypothesis.items()}
        adequate = tuple(hid for hid, sc in scores_by_hypothesis.items() if sc <= self.threshold_q)
        open_set = len(adequate) == 0

        shift_warn: str | None = None
        if test_amplitude is not None:
            lo, hi = self.cal_amplitude_range
            if test_amplitude < lo or test_amplitude > hi:
                shift_warn = (
                    f"Condition shift detected: excitation amplitude {test_amplitude:.2f} "
                    f"lies outside calibrated range [{lo:.2f}, {hi:.2f}]; exchangeability broken."
                )

        if open_set:
            msg = (
                "I cannot adequately explain this behaviour with the available models "
                f"(all candidate scores exceed conformal threshold {self.threshold_q:.3f})."
            )
        else:
            msg = f"Adequate candidate models within calibrated region: {', '.join(adequate)}."

        return AdequacyEvaluation(
            alpha=self.alpha,
            threshold_q=self.threshold_q,
            scores_by_hypothesis=dict(scores_by_hypothesis),
            p_values_by_hypothesis=p_vals,
            adequate_hypotheses=adequate,
            open_set_unknown=open_set,
            message=msg,
            exchangeability_shift_warning=shift_warn,
        )
