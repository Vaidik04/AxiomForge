"""Simulation runtime, input excitation generators, and sensor models."""

from axiomforge_engine.simulation.inputs import ExcitationSpec, InputKind, build_input_function
from axiomforge_engine.simulation.runtime import (
    NonFiniteStateError,
    SimulationError,
    SimulationResult,
    SolverDivergenceError,
    StepLimitExceededError,
    simulate_model,
)
from axiomforge_engine.simulation.sensor import SensorConfig, apply_sensor_model

__all__ = [
    "ExcitationSpec",
    "InputKind",
    "NonFiniteStateError",
    "SensorConfig",
    "SimulationError",
    "SimulationResult",
    "SolverDivergenceError",
    "StepLimitExceededError",
    "apply_sensor_model",
    "build_input_function",
    "simulate_model",
]
