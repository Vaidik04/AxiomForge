"""System family registry."""

from axiomforge_engine.systems.base import PhysicalSystemFamily, SystemFamily
from axiomforge_engine.systems.dc_motor import DCMotorSystem
from axiomforge_engine.systems.msd import MassSpringDamperSystem
from axiomforge_engine.systems.pendulum import NonlinearPendulumSystem

_REGISTRY: dict[SystemFamily, PhysicalSystemFamily] = {
    SystemFamily.MASS_SPRING_DAMPER: MassSpringDamperSystem(),
    SystemFamily.NONLINEAR_PENDULUM: NonlinearPendulumSystem(),
    SystemFamily.DC_MOTOR: DCMotorSystem(),
}


def get_system_family(family: SystemFamily | str) -> PhysicalSystemFamily:
    """Resolve a system family enum or string to its handler."""
    key = SystemFamily(family) if isinstance(family, str) else family
    return _REGISTRY[key]


__all__ = [
    "DCMotorSystem",
    "MassSpringDamperSystem",
    "NonlinearPendulumSystem",
    "PhysicalSystemFamily",
    "SystemFamily",
    "get_system_family",
]
