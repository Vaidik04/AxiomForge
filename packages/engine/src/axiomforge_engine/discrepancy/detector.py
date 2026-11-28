"""Structured residual discrepancy detection (descriptive only, never announces cause)."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy import stats


class DiscrepancyMetrics(BaseModel):
    """Quantitative residual statistics."""

    model_config = ConfigDict(frozen=True)

    rmse: float
    mae: float
    normalized_rmse: float
    max_abs_z: float
    error_growth_ratio: float
    lag1_autocorrelation: float
    ljung_box_stat: float
    ljung_box_pvalue: float
    dominant_period_hz: float
    periodicity_ratio: float
    cusum_max: float
    cusum_onset_time_s: float | None
    changepoint_time_s: float | None
    mean_bias: float
    bias_pvalue: float
    uncertainty_coverage_95: float | None


class DiscrepancyReport(BaseModel):
    """Structured discrepancy report. Deliberately contains no causal diagnosis."""

    model_config = ConfigDict(frozen=True)

    discrepancy_detected: bool
    severity: str  # "none" | "mild" | "moderate" | "severe"
    onset_time_s: float | None
    triggered_checks: tuple[str, ...]
    metrics: DiscrepancyMetrics
    warnings: tuple[str, ...] = ()


def _ljung_box(z: np.ndarray, lags: int = 10) -> tuple[float, float]:
    n = len(z)
    max_lag = min(lags, max(1, n // 4))
    z_c = z - np.mean(z)
    var = float(np.dot(z_c, z_c))
    if var <= 1e-18 or n <= max_lag + 1:
        return 0.0, 1.0
    q_stat = 0.0
    for k in range(1, max_lag + 1):
        acf_k = float(np.dot(z_c[:-k], z_c[k:]) / var)
        q_stat += (acf_k**2) / (n - k)
    q_stat *= n * (n + 2)
    p_val = float(stats.chi2.sf(q_stat, df=max_lag))
    return float(q_stat), p_val


def _detect_changepoint(z: np.ndarray, time: np.ndarray) -> float | None:
    """Single mean/variance binary-segmentation change-point check on standardized residuals."""
    n = len(z)
    if n < 20:
        return None
    sq = z**2
    total = float(np.sum(sq))
    if total <= 1e-12:
        return None
    cum = np.cumsum(sq)
    k = np.arange(5, n - 5)
    # Likelihood-ratio-like variance split score
    left_var = np.maximum(cum[k] / (k + 1), 1e-12)
    right_var = np.maximum((total - cum[k]) / (n - k - 1), 1e-12)
    full_var = total / n
    gain = n * np.log(max(full_var, 1e-12)) - (
        (k + 1) * np.log(left_var) + (n - k - 1) * np.log(right_var)
    )
    best_idx = int(np.argmax(gain))
    if float(gain[best_idx]) > 15.0:
        return float(time[k[best_idx]])
    return None


def analyze_discrepancy(
    time: np.ndarray,
    y_obs: np.ndarray,
    y_pred: np.ndarray,
    *,
    noise_std: float | None = None,
    pred_std: np.ndarray | None = None,
    cusum_threshold: float = 9.0,
    z_rms_threshold: float = 1.45,
) -> DiscrepancyReport:
    """Analyze residual r_t = y_obs - y_pred without attributing physical cause."""
    if len(time) != len(y_obs) or len(y_obs) != len(y_pred):
        raise ValueError("time, y_obs, and y_pred must have identical length.")
    if len(time) < 10:
        raise ValueError("At least 10 samples are required for discrepancy analysis.")

    r = np.asarray(y_obs, dtype=float) - np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(np.mean(r**2)))
    mae = float(np.mean(np.abs(r)))

    sig_rms = float(np.sqrt(np.mean(np.asarray(y_obs, dtype=float) ** 2)))
    norm_rmse = rmse / max(sig_rms, 1e-8)

    if pred_std is not None:
        sigma = np.maximum(np.asarray(pred_std, dtype=float), 1e-8)
    elif noise_std is not None and noise_std > 0:
        sigma = np.full_like(r, float(noise_std))
    else:
        # Robust MAD scale estimate on first differences to avoid masking smooth drift
        diff_scale = float(np.median(np.abs(np.diff(r))) / (0.6745 * np.sqrt(2.0)))
        sigma = np.full_like(r, max(diff_scale, 1e-6))

    z = r / sigma
    max_abs_z = float(np.max(np.abs(z)))
    z_rms = float(np.sqrt(np.mean(z**2)))

    half = len(r) // 2
    early_rmse = float(np.sqrt(np.mean(r[:half] ** 2)))
    late_rmse = float(np.sqrt(np.mean(r[half:] ** 2)))
    error_growth = late_rmse / max(early_rmse, 1e-9)

    z_c = z - np.mean(z)
    denom = float(np.dot(z_c, z_c))
    lag1_acf = float(np.dot(z_c[:-1], z_c[1:]) / denom) if denom > 1e-18 else 0.0
    lb_stat, lb_pval = _ljung_box(z)

    dt = float(np.median(np.diff(time)))
    freqs = np.fft.rfftfreq(len(z), d=max(dt, 1e-9))
    power = np.abs(np.fft.rfft(z - np.mean(z))) ** 2
    if len(power) > 1:
        peak_idx = int(np.argmax(power[1:]) + 1)
        dom_freq = float(freqs[peak_idx])
        periodicity_ratio = float(power[peak_idx] / max(float(np.sum(power[1:])), 1e-18))
    else:
        dom_freq = 0.0
        periodicity_ratio = 0.0

    # Two-sided CUSUM on standardized residuals (slack k=0.5)
    k_slack = 0.5
    s_pos = np.zeros_like(z)
    s_neg = np.zeros_like(z)
    cusum_onset: float | None = None
    for i in range(len(z)):
        prev_p = s_pos[i - 1] if i > 0 else 0.0
        prev_n = s_neg[i - 1] if i > 0 else 0.0
        s_pos[i] = max(0.0, prev_p + z[i] - k_slack)
        s_neg[i] = max(0.0, prev_n - z[i] - k_slack)
        if cusum_onset is None and (s_pos[i] > cusum_threshold or s_neg[i] > cusum_threshold):
            cusum_onset = float(time[i])
    cusum_max = float(max(np.max(s_pos), np.max(s_neg)))

    cp_time = _detect_changepoint(z, time)

    mean_bias = float(np.mean(r))
    t_res = stats.ttest_1samp(r, popmean=0.0)
    bias_pval = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0

    coverage_95 = float(np.mean(np.abs(z) <= 1.96)) if (pred_std is not None or noise_std) else None

    triggered: list[str] = []
    if cusum_onset is not None:
        triggered.append("cusum")
    if z_rms > z_rms_threshold:
        triggered.append("standardized_rms")
    if lb_pval < 0.001 and abs(lag1_acf) > 0.25:
        triggered.append("autocorrelation")
    if cp_time is not None:
        triggered.append("changepoint")
    if periodicity_ratio > 0.30:
        triggered.append("periodicity")
    if bias_pval < 0.001 and abs(float(np.mean(z))) > 0.35:
        triggered.append("systematic_bias")

    detected = len(triggered) > 0
    if not detected:
        severity = "none"
    elif z_rms > 4.0 or len(triggered) >= 4:
        severity = "severe"
    elif z_rms > 2.2 or len(triggered) >= 2:
        severity = "moderate"
    else:
        severity = "mild"

    onset = cusum_onset if cusum_onset is not None else cp_time

    return DiscrepancyReport(
        discrepancy_detected=detected,
        severity=severity,
        onset_time_s=onset,
        triggered_checks=tuple(triggered),
        metrics=DiscrepancyMetrics(
            rmse=rmse,
            mae=mae,
            normalized_rmse=norm_rmse,
            max_abs_z=max_abs_z,
            error_growth_ratio=error_growth,
            lag1_autocorrelation=lag1_acf,
            ljung_box_stat=lb_stat,
            ljung_box_pvalue=lb_pval,
            dominant_period_hz=dom_freq,
            periodicity_ratio=periodicity_ratio,
            cusum_max=cusum_max,
            cusum_onset_time_s=cusum_onset,
            changepoint_time_s=cp_time,
            mean_bias=mean_bias,
            bias_pvalue=bias_pval,
            uncertainty_coverage_95=coverage_95,
        ),
    )
