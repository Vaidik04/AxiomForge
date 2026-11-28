"""Single-component ablation study runner for CADI."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class AblationVariant(StrEnum):
    """Six mandated single-component ablations of CADI."""

    FULL_CADI = "full_cadi"
    NO_ACTIVE_SELECTION = "no_active_selection"
    NO_SENSOR_ESTIMATION = "no_sensor_estimation"
    NO_OPEN_SET_GATE = "no_open_set_gate"
    NO_STRUCTURAL_HYPOTHESES = "no_structural_hypotheses"
    NO_RISK_OPTIMIZATION = "no_risk_optimization"
    NO_IDENTIFIABILITY_ANALYSIS = "no_identifiability_analysis"


class AblationConfig(BaseModel):
    """Flags controlling which CADI component is ablated."""

    model_config = ConfigDict(frozen=True)

    variant: AblationVariant
    active_selection: bool = True
    joint_sensor_estimation: bool = True
    open_set_gate: bool = True
    structural_hypotheses: bool = True
    risk_optimization: bool = True
    identifiability_analysis: bool = True


def build_ablation_matrix() -> tuple[AblationConfig, ...]:
    """Return full CADI plus the six single-component ablations."""
    return (
        AblationConfig(variant=AblationVariant.FULL_CADI),
        AblationConfig(variant=AblationVariant.NO_ACTIVE_SELECTION, active_selection=False),
        AblationConfig(variant=AblationVariant.NO_SENSOR_ESTIMATION, joint_sensor_estimation=False),
        AblationConfig(variant=AblationVariant.NO_OPEN_SET_GATE, open_set_gate=False),
        AblationConfig(
            variant=AblationVariant.NO_STRUCTURAL_HYPOTHESES, structural_hypotheses=False
        ),
        AblationConfig(variant=AblationVariant.NO_RISK_OPTIMIZATION, risk_optimization=False),
        AblationConfig(
            variant=AblationVariant.NO_IDENTIFIABILITY_ANALYSIS, identifiability_analysis=False
        ),
    )
