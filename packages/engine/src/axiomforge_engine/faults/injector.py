"""Fault injection engine for parameter, structural, sensor, combined, and unknown faults."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from axiomforge_engine.simulation import (
    ExcitationSpec,
    SensorConfig,
    SimulationResult,
    simulate_model,
)
from axiomforge_engine.specs import ModelSpec, ParameterSpec, SolverSettings, StateSpec
from axiomforge_engine.systems import SystemFamily, get_system_family


class ErrorClass(StrEnum):
    """Canonical four-class diagnostic taxonomy plus nominal & combined."""

    NOMINAL = "nominal"
    PARAMETER_ERROR = "parameter_error"  # Class A
    STRUCTURAL_ERROR = "structural_error"  # Class B
    OBSERVATION_ERROR = "observation_error"  # Class C
    UNKNOWN = "unknown"  # Class D
    COMBINED = "combined"


class UnknownMechanismKind(StrEnum):
    """Out-of-grammar mechanisms absent from H0-H7 for open-set rejection."""

    NONE = "none"
    HYSTERESIS = "hysteresis"
    TIME_VARYING_STIFFNESS = "time_varying_stiffness"


class FaultSpec(BaseModel):
    """Declarative fault configuration applied to a reference physical system."""

    model_config = ConfigDict(frozen=True)

    fault_id: str
    error_class: ErrorClass
    true_hypothesis_id: str  # H0..H7 or combined label
    parameter_overrides: dict[str, float] = Field(default_factory=dict)
    include_coulomb_friction: bool = False
    include_quadratic_drag: bool = False
    include_cubic_stiffness: bool = False
    include_actuator_lag: bool = False
    sensor_override: SensorConfig | None = None
    unknown_mechanism: UnknownMechanismKind = UnknownMechanismKind.NONE
    unknown_strength: float = 0.0


@dataclass(frozen=True)
class FaultedEpisode:
    """Simulated reference trajectory paired with ground-truth diagnosis."""

    result: SimulationResult
    fault: FaultSpec
    family: SystemFamily
    parameter_config_hash: str


def build_faulted_spec(
    family: SystemFamily,
    fault: FaultSpec,
    *,
    base_parameter_overrides: Mapping[str, float] | None = None,
    solver_settings: SolverSettings | None = None,
) -> ModelSpec:
    """Construct the ground-truth ModelSpec corresponding to a FaultSpec."""
    system = get_system_family(family)
    merged_params = dict(base_parameter_overrides or {})
    merged_params.update(fault.parameter_overrides)

    base_spec = system.build_spec(
        include_coulomb_friction=fault.include_coulomb_friction,
        include_quadratic_drag=fault.include_quadratic_drag,
        include_cubic_stiffness=fault.include_cubic_stiffness,
        include_actuator_lag=fault.include_actuator_lag,
        parameter_overrides=merged_params,
        solver_settings=solver_settings,
        model_id=f"{family.value}_ref_{fault.fault_id}",
    )

    if fault.unknown_mechanism == UnknownMechanismKind.NONE:
        return base_spec

    # Inject out-of-grammar unknown physics via validated AST equations
    states = list(base_spec.states)
    params = list(base_spec.parameters)
    eqs = dict(base_spec.state_equations)
    vel_name = system.primary_velocity_state
    pos_name = system.primary_position_state

    if fault.unknown_mechanism == UnknownMechanismKind.HYSTERESIS:
        # Smooth Bouc-Wen-like internal hysteresis state z
        params.extend(
            [
                ParameterSpec(
                    name="Fh",
                    nominal=max(fault.unknown_strength, 0.5),
                    unit="N",
                    min_value=0.0,
                    max_value=500.0,
                ),
                ParameterSpec(
                    name="gamma_h",
                    nominal=2.0,
                    unit="1/m",
                    min_value=0.01,
                    max_value=100.0,
                ),
            ]
        )
        states.append(StateSpec(name="z_hyst", unit="m", default_initial=0.0))
        eqs["z_hyst"] = f"{vel_name} - gamma_h * abs({vel_name}) * z_hyst"
        inertia_sym = (
            "m"
            if family == SystemFamily.MASS_SPRING_DAMPER
            else ("(m * (L ** 2))" if family == SystemFamily.NONLINEAR_PENDULUM else "J")
        )
        eqs[vel_name] = f"({eqs[vel_name]}) - (Fh * z_hyst) / {inertia_sym}"

    elif fault.unknown_mechanism == UnknownMechanismKind.TIME_VARYING_STIFFNESS:
        params.extend(
            [
                ParameterSpec(
                    name="delta_tv",
                    nominal=max(fault.unknown_strength, 0.35),
                    unit="1",
                    min_value=0.0,
                    max_value=0.95,
                ),
                ParameterSpec(
                    name="omega_tv",
                    nominal=2.5,
                    unit="rad/s",
                    min_value=0.05,
                    max_value=50.0,
                ),
            ]
        )
        inertia_sym = (
            "m"
            if family == SystemFamily.MASS_SPRING_DAMPER
            else ("(m * (L ** 2))" if family == SystemFamily.NONLINEAR_PENDULUM else "J")
        )
        eqs[vel_name] = (
            f"({eqs[vel_name]}) - (delta_tv * sin(omega_tv * t) * {pos_name}) / {inertia_sym}"
        )

    return ModelSpec(
        model_id=base_spec.model_id,
        version=base_spec.version,
        family=base_spec.family,
        description=f"{base_spec.description} [unknown={fault.unknown_mechanism.value}]",
        states=tuple(states),
        inputs=base_spec.inputs,
        parameters=tuple(params),
        state_equations=eqs,
        measurement_equations=base_spec.measurement_equations,
        solver_settings=base_spec.solver_settings,
    )


def simulate_faulted_episode(
    family: SystemFamily,
    fault: FaultSpec,
    *,
    excitation: ExcitationSpec,
    t_span: tuple[float, float] = (0.0, 8.0),
    dt: float = 0.01,
    base_parameter_overrides: Mapping[str, float] | None = None,
    initial_conditions: Mapping[str, float] | None = None,
    default_sensor: SensorConfig | None = None,
    seed: int = 42,
    experiment_id: str = "ep_001",
) -> FaultedEpisode:
    """Simulate a faulted reference system and attach ground-truth diagnosis."""
    spec = build_faulted_spec(
        family,
        fault,
        base_parameter_overrides=base_parameter_overrides,
    )
    sensor = fault.sensor_override or default_sensor or SensorConfig(noise_std=0.005)
    result = simulate_model(
        spec,
        excitation=excitation,
        t_span=t_span,
        dt=dt,
        initial_conditions=initial_conditions,
        sensor=sensor,
        seed=seed,
        experiment_id=experiment_id,
    )
    return FaultedEpisode(
        result=result,
        fault=fault,
        family=family,
        parameter_config_hash=spec.model_sha256()[:16],
    )
