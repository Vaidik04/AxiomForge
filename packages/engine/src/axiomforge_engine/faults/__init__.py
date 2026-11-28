"""Fault injection utilities."""

from axiomforge_engine.faults.injector import (
    ErrorClass,
    FaultedEpisode,
    FaultSpec,
    UnknownMechanismKind,
    build_faulted_spec,
    simulate_faulted_episode,
)

__all__ = [
    "ErrorClass",
    "FaultSpec",
    "FaultedEpisode",
    "UnknownMechanismKind",
    "build_faulted_spec",
    "simulate_faulted_episode",
]
