"""DC motor physical system family with electrical, mechanical load, and actuator dynamics."""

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


class DCMotorSystem(PhysicalSystemFamily):
    """Armature-controlled DC motor with electrical dynamics, mechanical load, and actuator lag.

    States:
        theta: shaft angle (rad)
        omega: rotor angular velocity (rad/s)
        i_a: armature current (A)
        u_eff (optional): effective armature voltage after actuator lag (V)
    """

    family = SystemFamily.DC_MOTOR
    primary_position_state = "theta"
    primary_velocity_state = "omega"
    primary_input_name = "u"
    position_unit = "rad"
    velocity_unit = "rad/s"
    acceleration_unit = "rad/s^2"
    input_unit = "V"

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
                name="J", nominal=ov.get("J", 0.02), unit="kg*m^2", min_value=1e-4, max_value=50.0
            ),
            ParameterSpec(
                name="b",
                nominal=ov.get("b", 0.04),
                unit="N*m*s/rad",
                min_value=0.0,
                max_value=50.0,
            ),
            ParameterSpec(
                name="Kt", nominal=ov.get("Kt", 0.5), unit="N*m/A", min_value=1e-3, max_value=20.0
            ),
            ParameterSpec(
                name="Ke",
                nominal=ov.get("Ke", 0.5),
                unit="V*s/rad",
                min_value=1e-3,
                max_value=20.0,
            ),
            ParameterSpec(
                name="Ra", nominal=ov.get("Ra", 2.0), unit="Ohm", min_value=1e-2, max_value=200.0
            ),
            ParameterSpec(
                name="La", nominal=ov.get("La", 0.05), unit="H", min_value=1e-4, max_value=10.0
            ),
        ]
        states: list[StateSpec] = [
            StateSpec(name="theta", unit="rad", default_initial=0.0),
            StateSpec(name="omega", unit="rad/s", default_initial=0.0),
            StateSpec(name="i_a", unit="A", default_initial=0.0),
        ]

        drive_var = "u_eff" if include_actuator_lag else "u"
        mech_terms = ["Kt * i_a", "- b * omega"]

        if include_coulomb_friction:
            params.extend(
                [
                    ParameterSpec(
                        name="Fc",
                        nominal=ov.get("Fc", 0.15),
                        unit="N*m",
                        min_value=0.0,
                        max_value=50.0,
                    ),
                    ParameterSpec(
                        name="vs",
                        nominal=ov.get("vs", 0.1),
                        unit="rad/s",
                        min_value=1e-3,
                        max_value=10.0,
                    ),
                ]
            )
            mech_terms.append("- Fc * tanh(omega / vs)")

        if include_quadratic_drag:
            params.append(
                ParameterSpec(
                    name="cq",
                    nominal=ov.get("cq", 0.01),
                    unit="N*m*s^2/rad^2",
                    min_value=0.0,
                    max_value=20.0,
                )
            )
            mech_terms.append("- cq * abs(omega) * omega")

        if include_cubic_stiffness:
            params.append(
                ParameterSpec(
                    name="k3",
                    nominal=ov.get("k3", 0.05),
                    unit="N*m/rad^3",
                    min_value=-50.0,
                    max_value=100.0,
                )
            )
            mech_terms.append("- k3 * (theta ** 3)")

        state_equations = {
            "theta": "omega",
            "omega": f"({' '.join(mech_terms)}) / J",
            "i_a": f"({drive_var} - Ra * i_a - Ke * omega) / La",
        }

        if include_actuator_lag:
            params.append(
                ParameterSpec(
                    name="tau_a",
                    nominal=ov.get("tau_a", 0.03),
                    unit="s",
                    min_value=1e-4,
                    max_value=5.0,
                )
            )
            states.append(StateSpec(name="u_eff", unit="V", default_initial=0.0))
            state_equations["u_eff"] = "(u - u_eff) / tau_a"

        return ModelSpec(
            model_id=model_id or "dc_motor_model",
            version=version,
            family=self.family.value,
            description="DC motor electromechanical system",
            states=tuple(states),
            inputs=(InputSpecVar(name="u", unit="V"),),
            parameters=tuple(params),
            state_equations=state_equations,
            measurement_equations={"y_pos": "theta", "y_vel": "omega", "y_curr": "i_a"},
            solver_settings=solver_settings or SolverSettings(),
        )

    def derived_acceleration(
        self,
        state: Mapping[str, float],
        u_cmd: float,
        params: Mapping[str, float],
    ) -> float:
        _ = u_cmd
        theta = state["theta"]
        omega = state["omega"]
        i_a = state["i_a"]
        torque = params["Kt"] * i_a - params["b"] * omega
        if "Fc" in params and "vs" in params:
            torque -= params["Fc"] * math.tanh(omega / params["vs"])
        if "cq" in params:
            torque -= params["cq"] * abs(omega) * omega
        if "k3" in params:
            torque -= params["k3"] * (theta**3)
        return torque / params["J"]

    def conservative_energy(
        self,
        state: Mapping[str, float],
        params: Mapping[str, float],
    ) -> float | None:
        omega = state["omega"]
        i_a = state["i_a"]
        return 0.5 * params["J"] * (omega**2) + 0.5 * params["La"] * (i_a**2)
