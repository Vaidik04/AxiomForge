"""Mass-spring-damper physical system family."""

from __future__ import annotations

from collections.abc import Mapping

from axiomforge_engine.specs.model_spec import (
    ConstraintSpec,
    InputSpecVar,
    ModelSpec,
    ParameterSpec,
    SolverSettings,
    StateSpec,
)
from axiomforge_engine.systems.base import PhysicalSystemFamily, SystemFamily


class MassSpringDamperSystem(PhysicalSystemFamily):
    """Translational mass-spring-damper with optional nonlinear friction, drag, stiffness & lag.

    Nominal candidate model:
        m * x'' + c * x' + k * x = u(t)
    Reference full model:
        m * x'' = u_eff(t) - k*x - c*x' - Fc*tanh(x'/vs) - cq*|x'|*x' - k3*x^3
    """

    family = SystemFamily.MASS_SPRING_DAMPER
    primary_position_state = "x"
    primary_velocity_state = "v"
    primary_input_name = "u"
    position_unit = "m"
    velocity_unit = "m/s"
    acceleration_unit = "m/s^2"
    input_unit = "N"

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
        ov = dict(parameter_overrides or {})
        params: list[ParameterSpec] = [
            ParameterSpec(
                name="m", nominal=ov.get("m", 2.0), unit="kg", min_value=0.05, max_value=500.0
            ),
            ParameterSpec(
                name="c", nominal=ov.get("c", 0.4), unit="N*s/m", min_value=0.0, max_value=500.0
            ),
            ParameterSpec(
                name="k", nominal=ov.get("k", 8.0), unit="N/m", min_value=0.01, max_value=5000.0
            ),
        ]
        states: list[StateSpec] = [
            StateSpec(name="x", unit="m", default_initial=0.0),
            StateSpec(name="v", unit="m/s", default_initial=0.0),
        ]

        drive_var = "u_eff" if include_actuator_lag else "u"
        rhs_terms = [drive_var, "- k * x", "- c * v"]

        if include_coulomb_friction:
            params.extend(
                [
                    ParameterSpec(
                        name="Fc",
                        nominal=ov.get("Fc", 0.6),
                        unit="N",
                        min_value=0.0,
                        max_value=200.0,
                    ),
                    ParameterSpec(
                        name="vs",
                        nominal=ov.get("vs", 0.05),
                        unit="m/s",
                        min_value=1e-3,
                        max_value=5.0,
                    ),
                ]
            )
            rhs_terms.append("- Fc * tanh(v / vs)")

        if include_quadratic_drag:
            params.append(
                ParameterSpec(
                    name="cq",
                    nominal=ov.get("cq", 0.35),
                    unit="N*s^2/m^2",
                    min_value=0.0,
                    max_value=200.0,
                )
            )
            rhs_terms.append("- cq * abs(v) * v")

        if include_cubic_stiffness:
            params.append(
                ParameterSpec(
                    name="k3",
                    nominal=ov.get("k3", 4.0),
                    unit="N/m^3",
                    min_value=-500.0,
                    max_value=5000.0,
                )
            )
            rhs_terms.append("- k3 * (x ** 3)")

        state_equations = {
            "x": "v",
            "v": f"({' '.join(rhs_terms)}) / m",
        }

        if include_actuator_lag:
            params.append(
                ParameterSpec(
                    name="tau_a",
                    nominal=ov.get("tau_a", 0.08),
                    unit="s",
                    min_value=1e-4,
                    max_value=5.0,
                )
            )
            states.append(StateSpec(name="u_eff", unit="N", default_initial=0.0))
            state_equations["u_eff"] = "(u - u_eff) / tau_a"

        return ModelSpec(
            model_id=model_id or "msd_model",
            version=version,
            family=self.family.value,
            description="Mass-spring-damper system",
            states=tuple(states),
            inputs=(InputSpecVar(name="u", unit="N"),),
            parameters=tuple(params),
            state_equations=state_equations,
            measurement_equations={"y_pos": "x", "y_vel": "v"},
            constraints=(
                ConstraintSpec(name="positive_mass", expression="m > 0", description="m>0")
                if False
                else ()
            ),
            solver_settings=solver_settings or SolverSettings(),
        )

    def derived_acceleration(
        self,
        state: Mapping[str, float],
        u_cmd: float,
        params: Mapping[str, float],
    ) -> float:
        x = state["x"]
        v = state["v"]
        drive = state.get("u_eff", u_cmd)
        force = drive - params["k"] * x - params["c"] * v
        if "Fc" in params and "vs" in params:
            import math

            force -= params["Fc"] * math.tanh(v / params["vs"])
        if "cq" in params:
            force -= params["cq"] * abs(v) * v
        if "k3" in params:
            force -= params["k3"] * (x**3)
        return force / params["m"]

    def conservative_energy(
        self,
        state: Mapping[str, float],
        params: Mapping[str, float],
    ) -> float | None:
        x = state["x"]
        v = state["v"]
        kinetic = 0.5 * params["m"] * (v**2)
        potential = 0.5 * params["k"] * (x**2)
        if "k3" in params:
            potential += 0.25 * params["k3"] * (x**4)
        return kinetic + potential
