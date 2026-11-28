"""Deterministic physical excitation input generators."""

from __future__ import annotations

import math
from collections.abc import Callable
from enum import StrEnum

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class InputKind(StrEnum):
    """Supported deterministic excitation profiles."""

    ZERO = "zero"
    STEP = "step"
    IMPULSE_PULSE = "impulse_pulse"
    SINE = "sine"
    MULTI_SINE = "multi_sine"
    CHIRP = "chirp"
    PRBS = "prbs"


class ExcitationSpec(BaseModel):
    """Declarative specification for an external input signal u(t)."""

    model_config = ConfigDict(frozen=True)

    kind: InputKind = InputKind.STEP
    amplitude: float = 1.0
    t_start: float = 0.0
    frequency_hz: float = 1.0
    frequencies_hz: tuple[float, ...] = (0.5, 1.5, 3.0)
    f_end_hz: float = 4.0
    duration_s: float = 10.0
    pulse_width_s: float = 0.05
    pulse_center_s: float = 0.5
    prbs_step_s: float = 0.2
    seed: int = 42
    extra_metadata: dict[str, float] = Field(default_factory=dict)


def build_input_function(spec: ExcitationSpec) -> Callable[[float], float]:
    """Compile an ExcitationSpec into a deterministic callable u(t)."""
    if spec.kind == InputKind.ZERO:
        return lambda _t: 0.0

    if spec.kind == InputKind.STEP:
        return lambda t: spec.amplitude if t >= spec.t_start else 0.0

    if spec.kind == InputKind.IMPULSE_PULSE:
        # Smooth Gaussian pulse with unit integral * amplitude for RK45 compatibility
        sigma = max(spec.pulse_width_s / 2.5, 1e-4)
        norm = 1.0 / (sigma * math.sqrt(2.0 * math.pi))
        return lambda t: (
            spec.amplitude * norm * math.exp(-0.5 * ((t - spec.pulse_center_s) / sigma) ** 2)
        )

    if spec.kind == InputKind.SINE:
        omega = 2.0 * math.pi * spec.frequency_hz
        return lambda t: (
            spec.amplitude * math.sin(omega * max(0.0, t - spec.t_start))
            if t >= spec.t_start
            else 0.0
        )

    if spec.kind == InputKind.MULTI_SINE:
        freqs = spec.frequencies_hz or (1.0,)
        rng = np.random.default_rng(np.random.SeedSequence(spec.seed))
        phases = rng.uniform(0.0, 2.0 * math.pi, size=len(freqs))
        amp_each = spec.amplitude / max(len(freqs), 1)
        omegas = tuple(2.0 * math.pi * f for f in freqs)
        phases_t = tuple(float(p) for p in phases)

        def _multi(t: float) -> float:
            if t < spec.t_start:
                return 0.0
            dt = t - spec.t_start
            return sum(
                amp_each * math.sin(w * dt + ph) for w, ph in zip(omegas, phases_t, strict=True)
            )

        return _multi

    if spec.kind == InputKind.CHIRP:
        f0 = spec.frequency_hz
        f1 = spec.f_end_hz
        dur = max(spec.duration_s - spec.t_start, 1e-3)
        slope = (f1 - f0) / dur

        def _chirp(t: float) -> float:
            if t < spec.t_start:
                return 0.0
            tau = t - spec.t_start
            phase = 2.0 * math.pi * (f0 * tau + 0.5 * slope * tau * tau)
            return spec.amplitude * math.sin(phase)

        return _chirp

    if spec.kind == InputKind.PRBS:
        step_s = max(spec.prbs_step_s, 1e-3)
        n_bits = math.ceil(max(spec.duration_s, step_s) / step_s) + 2
        rng = np.random.default_rng(np.random.SeedSequence(spec.seed))
        levels = rng.choice([-1.0, 1.0], size=n_bits) * spec.amplitude

        def _prbs(t: float) -> float:
            if t < spec.t_start:
                return 0.0
            idx = min(int((t - spec.t_start) / step_s), len(levels) - 1)
            return float(levels[idx])

        return _prbs

    raise ValueError(f"Unsupported input kind: {spec.kind}")
