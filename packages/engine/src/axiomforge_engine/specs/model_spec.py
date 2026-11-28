"""Declarative physical model specification with AST-validated equations."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from axiomforge_engine.provenance import canonical_sha256
from axiomforge_engine.specs.expression import CompiledExpression, compile_expression


class StateSpec(BaseModel):
    """State variable definition."""

    model_config = ConfigDict(frozen=True)

    name: str
    unit: str
    default_initial: float = 0.0
    min_value: float | None = None
    max_value: float | None = None


class InputSpecVar(BaseModel):
    """External excitation input variable definition."""

    model_config = ConfigDict(frozen=True)

    name: str
    unit: str
    min_value: float | None = None
    max_value: float | None = None


class ParameterSpec(BaseModel):
    """Physical or actuator parameter definition with valid bounds."""

    model_config = ConfigDict(frozen=True)

    name: str
    nominal: float
    unit: str
    min_value: float
    max_value: float

    @model_validator(mode="after")
    def _check_bounds(self) -> ParameterSpec:
        if self.min_value > self.max_value:
            raise ValueError(
                f"Parameter '{self.name}' min_value ({self.min_value}) > "
                f"max_value ({self.max_value})."
            )
        if not (self.min_value <= self.nominal <= self.max_value):
            raise ValueError(
                f"Parameter '{self.name}' nominal ({self.nominal}) outside "
                f"[{self.min_value}, {self.max_value}]."
            )
        return self


class ConstraintSpec(BaseModel):
    """Algebraic or physical invariant constraint."""

    model_config = ConfigDict(frozen=True)

    name: str
    expression: str
    description: str = ""


class SolverSettings(BaseModel):
    """ODE numerical integration settings."""

    model_config = ConfigDict(frozen=True)

    method: Literal["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"] = "RK45"
    rtol: float = Field(default=1e-7, gt=0.0, le=1e-1)
    atol: float = Field(default=1e-9, gt=0.0, le=1e-1)
    max_step: float | None = Field(default=None, gt=0.0)
    max_nfev: int = Field(default=200_000, ge=100, le=5_000_000)
    wall_timeout_s: float = Field(default=30.0, gt=0.0, le=300.0)


class ModelSpec(BaseModel):
    """Immutable declarative physical model specification."""

    model_config = ConfigDict(frozen=True)

    model_id: str
    version: str = "1.0.0"
    family: str
    description: str = ""
    states: tuple[StateSpec, ...]
    inputs: tuple[InputSpecVar, ...]
    parameters: tuple[ParameterSpec, ...]
    state_equations: dict[str, str]
    measurement_equations: dict[str, str]
    constraints: tuple[ConstraintSpec, ...] = ()
    solver_settings: SolverSettings = Field(default_factory=SolverSettings)

    @model_validator(mode="after")
    def _validate_equations(self) -> ModelSpec:
        state_names = {s.name for s in self.states}
        input_names = {i.name for i in self.inputs}
        param_names = {p.name for p in self.parameters}

        if len(state_names) != len(self.states):
            raise ValueError("Duplicate state names in ModelSpec.")
        if len(param_names) != len(self.parameters):
            raise ValueError("Duplicate parameter names in ModelSpec.")

        allowed = state_names | input_names | param_names | {"t"}
        if set(self.state_equations.keys()) != state_names:
            raise ValueError(
                f"state_equations keys must exactly match declared states: {sorted(state_names)}"
            )

        for eq in self.state_equations.values():
            compile_expression(eq, allowed)
        for eq in self.measurement_equations.values():
            compile_expression(eq, allowed)
        for constraint in self.constraints:
            compile_expression(constraint.expression, allowed)
        return self

    def allowed_symbols(self) -> frozenset[str]:
        """Return all valid symbols declared in this model."""
        return frozenset(
            {s.name for s in self.states}
            | {i.name for i in self.inputs}
            | {p.name for p in self.parameters}
            | {"t"}
        )

    def compile_state_equations(self) -> dict[str, CompiledExpression]:
        """Compile all state derivative equations."""
        allowed = self.allowed_symbols()
        return {
            name: compile_expression(expr, allowed) for name, expr in self.state_equations.items()
        }

    def compile_measurement_equations(self) -> dict[str, CompiledExpression]:
        """Compile all measurement equations."""
        allowed = self.allowed_symbols()
        return {
            name: compile_expression(expr, allowed)
            for name, expr in self.measurement_equations.items()
        }

    def nominal_parameters(self) -> dict[str, float]:
        """Return mapping of parameter names to nominal values."""
        return {p.name: p.nominal for p in self.parameters}

    def default_initial_conditions(self) -> dict[str, float]:
        """Return mapping of state names to default initial values."""
        return {s.name: s.default_initial for s in self.states}

    def model_sha256(self) -> str:
        """Return deterministic SHA-256 hash of canonical JSON representation."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return canonical_sha256(payload)
