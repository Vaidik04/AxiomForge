"""Identifiability and confounding analysis via Fisher Information and posterior correlation."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from axiomforge_engine.inference.bayesian import BayesianFitResult
from axiomforge_engine.inference.mle import HypothesisMLEFit


class IdentifiabilityReport(BaseModel):
    """Parameter and structural identifiability diagnostics."""

    model_config = ConfigDict(frozen=True)

    is_identifiable: bool
    fim_condition_number: float
    min_eigenvalue: float
    confounded_pairs: tuple[tuple[str, str, float], ...]
    warnings: tuple[str, ...] = ()


def analyze_identifiability(
    mle_fit: HypothesisMLEFit,
    bayesian_fit: BayesianFitResult | None = None,
    *,
    cond_threshold: float = 1e6,
    corr_threshold: float = 0.88,
) -> IdentifiabilityReport:
    """Evaluate Fisher Information conditioning and parameter collinearity."""
    k = len(mle_fit.param_names)
    if k == 0:
        return IdentifiabilityReport(
            is_identifiable=True,
            fim_condition_number=1.0,
            min_eigenvalue=1.0,
            confounded_pairs=(),
        )

    fim = mle_fit.jacobian.T @ mle_fit.jacobian
    eigvals = np.linalg.eigvalsh(fim)
    min_eig = float(max(eigvals[0], 0.0))
    max_eig = float(max(eigvals[-1], 1e-12))
    cond = float(max_eig / max(min_eig, 1e-12))

    confounded: list[tuple[str, str, float]] = []
    warnings: list[str] = []

    if cond > cond_threshold or min_eig < 1e-6:
        warnings.append(
            f"Ill-conditioned Fisher Information Matrix (cond={cond:.2e}, min_eig={min_eig:.2e})."
        )

    if bayesian_fit is not None and k >= 2:
        mat = np.column_stack(
            [bayesian_fit.posterior_samples[n].ravel() for n in mle_fit.param_names]
        )
        corr = np.corrcoef(mat, rowvar=False)
        for i in range(k):
            for j in range(i + 1, k):
                rho = float(corr[i, j]) if np.isfinite(corr[i, j]) else 0.0
                if abs(rho) > corr_threshold:
                    confounded.append((mle_fit.param_names[i], mle_fit.param_names[j], rho))
                    warnings.append(
                        f"Strong posterior confounding between '{mle_fit.param_names[i]}' "
                        f"and '{mle_fit.param_names[j]}' (r={rho:.3f})."
                    )

    is_id = (cond <= cond_threshold) and (min_eig >= 1e-6) and (len(confounded) == 0)
    return IdentifiabilityReport(
        is_identifiable=is_id,
        fim_condition_number=cond,
        min_eigenvalue=min_eig,
        confounded_pairs=tuple(confounded),
        warnings=tuple(warnings),
    )
