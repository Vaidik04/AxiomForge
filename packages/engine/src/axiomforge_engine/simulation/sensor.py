"""Observation / sensor model: scale, bias, measurement delay, and seeded noise."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class SensorConfig(BaseModel):
    """Observation channel distortion and noise configuration."""

    model_config = ConfigDict(frozen=True)

    scale: float = Field(default=1.0, gt=0.0)
    bias: float = 0.0
    delay_s: float = Field(default=0.0, ge=0.0)
    noise_std: float = Field(default=0.0, ge=0.0)
    velocity_noise_std: float = Field(default=0.0, ge=0.0)
    accel_noise_std: float = Field(default=0.0, ge=0.0)
    measure_acceleration: bool = False


def apply_sensor_model(
    *,
    time: np.ndarray,
    t0: float,
    dense_eval: Callable[[np.ndarray], np.ndarray],
    pos_idx: int,
    vel_idx: int,
    derived_accel: np.ndarray,
    sensor: SensorConfig,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Apply scale, bias, time delay, and seeded Gaussian noise to simulated states.

    Pre-t0 delayed times are clamped to t0 (initial state).
    """
    t_query = np.maximum(t0, time - sensor.delay_s)
    delayed_states = dense_eval(t_query)

    rng = np.random.default_rng(np.random.SeedSequence(seed))

    pos_clean = sensor.scale * delayed_states[pos_idx] + sensor.bias
    vel_clean = sensor.scale * delayed_states[vel_idx]

    pos_noise = rng.normal(0.0, sensor.noise_std, size=time.shape) if sensor.noise_std > 0 else 0.0
    vel_noise = (
        rng.normal(0.0, sensor.velocity_noise_std, size=time.shape)
        if sensor.velocity_noise_std > 0
        else 0.0
    )

    measured_pos = pos_clean + pos_noise
    measured_vel = vel_clean + vel_noise

    measured_acc: np.ndarray | None = None
    if sensor.measure_acceleration:
        if sensor.delay_s > 0:
            acc_delayed = np.interp(t_query, time, derived_accel)
        else:
            acc_delayed = derived_accel
        acc_noise = (
            rng.normal(0.0, sensor.accel_noise_std, size=time.shape)
            if sensor.accel_noise_std > 0
            else 0.0
        )
        measured_acc = sensor.scale * acc_delayed + sensor.bias + acc_noise

    return measured_pos, measured_vel, measured_acc
