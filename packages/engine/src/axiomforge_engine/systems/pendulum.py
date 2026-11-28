"""Nonlinear pendulum physical system family."""

from __future__ import annotations

import math
from collections.abc import Mapping

from axiomforge_engine.specs.model_spec import (
    InputSpecVar,
    ModelSpec,
    ParameterSpec,
    SolverSettings,
    StateSpec,
)
from axiomforge_engine.systems.base import PhysicalSystemFamily, SystemFamily


class NonlinearPendulumSystem(PhysicalSystemFamily):
    """Rotational nonlinear pendulum with damping, friction, drag, cubic restoring & actuator lag.

    Nominal candidate model:
        (m * L^2) * theta'' = u(t) - m*g*L*sin(theta) - c*theta'
    """

    family = SystemFamily.NONLINEAR_PENDULUM
    primary_position_state = "theta"
    primary_velocity_state = "omega"
    primary_input_name = "u"
    position_unit = "rad"
    velocity_unit = "rad/s"
    acceleration_unit = "rad/s^2"
    input_unit = "N*m"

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
                name="m", nominal=ov.get("m", 1.5), unit="kg", min_value=0.05, max_value=200.0
            ),
            ParameterSpec(
                name="L", nominal=ov.get("L", 0.8), unit="m", min_value=0.05, max_value=20.0
            ),
            ParameterSpec(
                name="g", nominal=ov.get("g", 9.81), unit="m/s^2", min_value=0.1, max_value=30.0
            ),
            ParameterSpec(
                name="c",
                nominal=ov.get("c", 0.25),
                unit="N*m*s/rad",
                min_value=0.0,
                max_value=200.0,
            ),
        ]
        states: list[StateSpec] = [
            StateSpec(name="theta", unit="rad", default_initial=0.0),
            StateSpec(name="omega", unit="rad/s", default_initial=0.0),
        ]

        drive_var = "u_eff" if include_actuator_lag else "u"
        rhs_terms = [drive_var, "- m * g * L * sin(theta)", "- c * omega"]

        if include_coulomb_friction:
            params.extend(
                [
                    ParameterSpec(
                        name="Fc",
                        nominal=ov.get("Fc", 0.4),
                        unit="N*m",
                        min_value=0.0,
                        max_value=100.0,
                    ),
                    ParameterSpec(
                        name="vs",
                        nominal=ov.get("vs", 0.05),
                        unit="rad/s",
                        min_value=1e-3,
                        max_value=5.0,
                    ),
                ]
            )
            rhs_terms.append("- Fc * tanh(omega / vs)")

        if include_quadratic_drag:
            params.append(
                ParameterSpec(
                    name="cq",
                    nominal=ov.get("cq", 0.2),
                    unit="N*m*s^2/rad^2",
                    min_value=0.0,
                    max_value=100.0,
                )
            )
            rhs_terms.append("- cq * abs(omega) * omega")

        if include_cubic_stiffness:
            params.append(
                ParameterSpec(
                    name="k3",
                    nominal=ov.get("k3", 2.0),
                    unit="N*m/rad^3",
                    min_value=-200.0,
                    max_value=500.0,
                )
            )
            rhs_terms.append("- k3 * (theta ** 3)")

        state_equations = {
            "theta": "omega",
            "omega": f"({' '.join(rhs_terms)}) / (m * (L ** 2))",
        }

        if include_actuator_lag:
            params.append(
                ParameterSpec(
                    name="tau_a",
                    nominal=ov.get("tau_a", 0.06),
                    unit="s",
                    min_value=1e-4,
                    max_value=5.0,
                )
            )
            states.append(StateSpec(name="u_eff", unit="N*m", default_initial=0.0))
            state_equations["u_eff"] = "(u - u_eff) / tau_a"

        return ModelSpec(
            model_id=model_id or "nonlinear_pendulum_model",
            version=version,
            family=self.family.value,
            description="Nonlinear pendulum system",
            states=tuple(states),
            inputs=(InputSpecVar(name="u", unit="N*m"),),
            parameters=tuple(params),
            state_equations=state_equations,
            measurement_equations={"y_pos": "theta", "y_vel": "omega"},
            solver_settings=solver_settings or SolverSettings(),
        )

    def derived_acceleration(
        self,
        state: Mapping[str, float],
        u_cmd: float,
        params: Mapping[str, float],
    ) -> float:
        theta = state["theta"]
        omega = state["omega"]
        drive = state.get("u_eff", u_cmd)
        inertia = params["m"] * (params["L"] ** 2)
        torque = (
            drive - params["m"] * params["g"] * params["L"] * math.sin(theta) - params["c"] * omega
        )
        if "Fc" in params and "vs" in params:
            torque -= params["Fc"] * math.tanh(omega / params["vs"])
        if "cq" in params:
            torque -= params["cq"] * abs(omega) * omega
        if "k3" in params:
            torque -= params["k3"] * (theta**3)
        return torque / inertia

    def conservative_energy(
        self,
        state: Mapping[str, float],
        params: Mapping[str, float],
    ) -> float | None:
        theta = state["theta"]
        omega = state["omega"]
        inertia = params["m"] * (params["L"] ** 2)
        kinetic = 0.5 * inertia * (omega**2)
        potential = params["m"] * params["g"] * params["L"] * (1.0 - math.cos(theta))
        if "k3" in params:
            potential += 0.25 * params["k3"] * (theta**4)
        return kinetic + potential
