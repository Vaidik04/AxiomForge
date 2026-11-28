"""Controlled physical-grammar hypothesis library (H0-H7).

Hypotheses are strictly constructed from validated physical grammar rules,
never from free-form LLM-generated equations.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from axiomforge_engine.faults import ErrorClass
from axiomforge_engine.specs import ModelSpec
from axiomforge_engine.systems import SystemFamily, get_system_family


class HypothesisSpec(BaseModel):
    """Declarative candidate hypothesis in the CADI library."""

    model_config = ConfigDict(frozen=True)

    hypothesis_id: str
    error_class: ErrorClass
    description: str
    model_spec: ModelSpec | None = None
    free_physical_params: tuple[str, ...] = ()
    free_sensor_params: tuple[str, ...] = ()
    param_bounds: dict[str, tuple[float, float]] = Field(default_factory=dict)
    complexity_score: float = 0.0
    applicability_conditions: tuple[str, ...] = ()
    is_open_set_fallback: bool = False


def validate_hypothesis_spec(h: HypothesisSpec) -> None:
    """Independently verify mathematical and bound validity of a hypothesis."""
    if h.is_open_set_fallback:
        return
    if h.model_spec is None:
        raise ValueError(f"Non-fallback hypothesis '{h.hypothesis_id}' must carry a ModelSpec.")
    h.model_spec.compile_state_equations()
    spec_params = {p.name for p in h.model_spec.parameters}
    for pname in h.free_physical_params:
        if pname not in spec_params:
            raise ValueError(f"Hypothesis '{h.hypothesis_id}' references unknown param '{pname}'.")
        lo, hi = h.param_bounds[pname]
        if lo >= hi:
            raise ValueError(f"Invalid bounds [{lo}, {hi}] for '{pname}' in '{h.hypothesis_id}'.")


def build_hypothesis_library(
    family: SystemFamily,
    *,
    include_sensor_nuisance: bool = True,
    include_structural: bool = True,
) -> list[HypothesisSpec]:
    """Build the validated H0-H7 hypothesis library for a physical system family."""
    sys_fam = get_system_family(family)
    damping_param = "b" if family == SystemFamily.DC_MOTOR else "c"
    stiffness_param = "k" if family == SystemFamily.MASS_SPRING_DAMPER else None

    # H0: Nominal original model (no free parameters; fixed nominal)
    nom_spec = sys_fam.build_spec(model_id=f"{family.value}_H0")
    h0 = HypothesisSpec(
        hypothesis_id="H0",
        error_class=ErrorClass.NOMINAL,
        description="Original nominal model with fixed nominal parameters",
        model_spec=nom_spec,
        free_physical_params=(),
        free_sensor_params=(),
        param_bounds={},
        complexity_score=0.0,
        applicability_conditions=("nominal_operating_regime",),
    )

    # H1: Parametric re-estimation (damping and optionally stiffness)
    h1_params = (damping_param, stiffness_param) if stiffness_param else (damping_param,)
    h1_bounds = {
        p.name: (p.min_value, p.max_value) for p in nom_spec.parameters if p.name in h1_params
    }
    h1 = HypothesisSpec(
        hypothesis_id="H1",
        error_class=ErrorClass.PARAMETER_ERROR,
        description="Re-estimated physical damping/stiffness parameters",
        model_spec=sys_fam.build_spec(model_id=f"{family.value}_H1"),
        free_physical_params=h1_params,
        free_sensor_params=("bias",) if include_sensor_nuisance else (),
        param_bounds={
            **h1_bounds,
            **({"bias": (-0.5, 0.5)} if include_sensor_nuisance else {}),
        },
        complexity_score=float(len(h1_params)),
        applicability_conditions=("correct_structural_equations",),
    )

    hypotheses: list[HypothesisSpec] = [h0, h1]

    if include_structural:
        # H2: Add Coulomb friction (tanh-smoothed)
        spec_h2 = sys_fam.build_spec(include_coulomb_friction=True, model_id=f"{family.value}_H2")
        p_h2 = {p.name: (p.min_value, p.max_value) for p in spec_h2.parameters}
        hypotheses.append(
            HypothesisSpec(
                hypothesis_id="H2",
                error_class=ErrorClass.STRUCTURAL_ERROR,
                description="Add tanh-smoothed Coulomb dry friction",
                model_spec=spec_h2,
                free_physical_params=("Fc", damping_param),
                free_sensor_params=(),
                param_bounds={"Fc": p_h2["Fc"], damping_param: p_h2[damping_param]},
                complexity_score=2.5,
                applicability_conditions=("sliding_or_bearing_contact",),
            )
        )

        # H3: Add quadratic drag
        spec_h3 = sys_fam.build_spec(include_quadratic_drag=True, model_id=f"{family.value}_H3")
        p_h3 = {p.name: (p.min_value, p.max_value) for p in spec_h3.parameters}
        hypotheses.append(
            HypothesisSpec(
                hypothesis_id="H3",
                error_class=ErrorClass.STRUCTURAL_ERROR,
                description="Add quadratic aerodynamic/fluid drag",
                model_spec=spec_h3,
                free_physical_params=("cq", damping_param),
                free_sensor_params=(),
                param_bounds={"cq": p_h3["cq"], damping_param: p_h3[damping_param]},
                complexity_score=2.5,
                applicability_conditions=("high_velocity_turbulent_drag",),
            )
        )

        # H4: Add cubic stiffness
        spec_h4 = sys_fam.build_spec(include_cubic_stiffness=True, model_id=f"{family.value}_H4")
        p_h4 = {p.name: (p.min_value, p.max_value) for p in spec_h4.parameters}
        hypotheses.append(
            HypothesisSpec(
                hypothesis_id="H4",
                error_class=ErrorClass.STRUCTURAL_ERROR,
                description="Add cubic nonlinear restoring stiffness",
                model_spec=spec_h4,
                free_physical_params=("k3",),
                free_sensor_params=(),
                param_bounds={"k3": p_h4["k3"]},
                complexity_score=2.0,
                applicability_conditions=("large_displacement_nonlinearity",),
            )
        )

        # H5: Add actuator lag
        spec_h5 = sys_fam.build_spec(include_actuator_lag=True, model_id=f"{family.value}_H5")
        p_h5 = {p.name: (p.min_value, p.max_value) for p in spec_h5.parameters}
        hypotheses.append(
            HypothesisSpec(
                hypothesis_id="H5",
                error_class=ErrorClass.STRUCTURAL_ERROR,
                description="Add first-order actuator response lag",
                model_spec=spec_h5,
                free_physical_params=("tau_a",),
                free_sensor_params=(),
                param_bounds={"tau_a": p_h5["tau_a"]},
                complexity_score=2.0,
                applicability_conditions=("bandwidth_limited_actuator",),
            )
        )

    # H6: Observation error (sensor scale, bias, delay)
    hypotheses.append(
        HypothesisSpec(
            hypothesis_id="H6",
            error_class=ErrorClass.OBSERVATION_ERROR,
            description="Sensor gain/scale, offset bias, and measurement delay",
            model_spec=sys_fam.build_spec(model_id=f"{family.value}_H6"),
            free_physical_params=(),
            free_sensor_params=("scale", "bias", "delay_s"),
            param_bounds={"scale": (0.5, 2.0), "bias": (-1.0, 1.0), "delay_s": (0.0, 0.25)},
            complexity_score=2.5,
            applicability_conditions=("sensor_calibration_or_latency_fault",),
        )
    )

    # H7: Open-set unknown mechanism sentinel
    hypotheses.append(
        HypothesisSpec(
            hypothesis_id="H7",
            error_class=ErrorClass.UNKNOWN,
            description="Unknown mechanism outside controlled physical grammar",
            model_spec=None,
            complexity_score=10.0,
            is_open_set_fallback=True,
        )
    )

    for hyp in hypotheses:
        validate_hypothesis_spec(hyp)

    return hypotheses
