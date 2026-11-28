"""Model adequacy testing and open-set rejection."""

from axiomforge_engine.adequacy.conformal import (
    AdequacyEvaluation,
    ConformalAdequacyGate,
    compute_trajectory_nonconformity,
)

__all__ = [
    "AdequacyEvaluation",
    "ConformalAdequacyGate",
    "compute_trajectory_nonconformity",
]
