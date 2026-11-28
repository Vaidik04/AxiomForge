"""Common abstract interface for supported physical system families."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from enum import StrEnum

from axiomforge_engine.specs.model_spec import ModelSpec, SolverSettings


class SystemFamily(StrEnum):
    """Supported physical system families."""

    MASS_SPRING_DAMPER = "mass_spring_damper"
    NONLINEAR_PENDULUM = "nonlinear_pendulum"
    DC_MOTOR = "dc_motor"


class PhysicalSystemFamily(ABC):
    """Abstract base class unifying the three supported physical domains."""

    family: SystemFamily
    primary_position_state: str
    primary_velocity_state: str
    primary_input_name: str
    position_unit: str
    velocity_unit: str
    acceleration_unit: str
    input_unit: str

    @abstractmethod
    def build_spec(
        self,
        *,
        include_coulomb_friction: bool = False,
        include_quadratic_drag: bool = False,
        include_cubic_stiffness: bool = False,
        include_actuator_lag: bool = False,
        parameter_overrides: Mapping[str, float] | None = None,
        solver_settings: SolverSettings | None = None,
        model_id: str | None = None,
        version: str = "1.0.0",
    ) -> ModelSpec:
        """Construct a declarative ModelSpec for nominal or structurally extended physics."""

    @abstractmethod
    def derived_acceleration(
        self,
        state: Mapping[str, float],
        u_cmd: float,
        params: Mapping[str, float],
    ) -> float:
        """Compute exact model-derived generalized acceleration (d^2q/dt^2)."""

    @abstractmethod
    def conservative_energy(
        self,
        state: Mapping[str, float],
        params: Mapping[str, float],
    ) -> float | None:
        """Return total mechanical/conservative energy when well-defined, else None."""
