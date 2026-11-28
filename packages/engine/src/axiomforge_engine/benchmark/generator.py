"""AXIOM-DiagBench Alpha benchmark generator (1,000-2,000 episodes)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from axiomforge_engine.benchmark.splits import (
    BenchmarkEpisodeRecord,
    SplitName,
    verify_no_split_leakage,
)
from axiomforge_engine.benchmark.storage import DatasetManifest, write_trajectory_parquet
from axiomforge_engine.faults import (
    ErrorClass,
    FaultSpec,
    UnknownMechanismKind,
    simulate_faulted_episode,
)
from axiomforge_engine.simulation import ExcitationSpec, InputKind, SensorConfig
from axiomforge_engine.systems import SystemFamily, get_system_family


class BenchmarkConfig(BaseModel):
    """Configuration for generating AXIOM-DiagBench Alpha."""

    model_config = ConfigDict(frozen=True)

    n_episodes: int = Field(default=1200, ge=100, le=5000)
    seed: int = 42
    dt: float = 0.02
    duration_s: float = 6.0
    noise_levels: tuple[float, ...] = (0.002, 0.01, 0.03)
    write_parquet_limit: int | None = None


def _default_fault_catalogue() -> tuple[FaultSpec, ...]:
    return (
        FaultSpec(
            fault_id="nominal",
            error_class=ErrorClass.NOMINAL,
            true_hypothesis_id="H0",
        ),
        FaultSpec(
            fault_id="param_damping_high",
            error_class=ErrorClass.PARAMETER_ERROR,
            true_hypothesis_id="H1",
            parameter_overrides={"c": 1.2},
        ),
        FaultSpec(
            fault_id="coulomb_friction",
            error_class=ErrorClass.STRUCTURAL_ERROR,
            true_hypothesis_id="H2",
            include_coulomb_friction=True,
            parameter_overrides={"Fc": 0.65, "vs": 0.05},
        ),
        FaultSpec(
            fault_id="quadratic_drag",
            error_class=ErrorClass.STRUCTURAL_ERROR,
            true_hypothesis_id="H3",
            include_quadratic_drag=True,
            parameter_overrides={"cq": 0.4},
        ),
        FaultSpec(
            fault_id="cubic_stiffness",
            error_class=ErrorClass.STRUCTURAL_ERROR,
            true_hypothesis_id="H4",
            include_cubic_stiffness=True,
            parameter_overrides={"k3": 6.0},
        ),
        FaultSpec(
            fault_id="actuator_lag",
            error_class=ErrorClass.STRUCTURAL_ERROR,
            true_hypothesis_id="H5",
            include_actuator_lag=True,
            parameter_overrides={"tau_a": 0.12},
        ),
        FaultSpec(
            fault_id="sensor_bias_scale_delay",
            error_class=ErrorClass.OBSERVATION_ERROR,
            true_hypothesis_id="H6",
            sensor_override=SensorConfig(scale=1.15, bias=0.05, delay_s=0.04, noise_std=0.008),
        ),
        FaultSpec(
            fault_id="combined_param_and_coulomb",
            error_class=ErrorClass.COMBINED,
            true_hypothesis_id="H1+H2",
            include_coulomb_friction=True,
            parameter_overrides={"c": 0.75, "Fc": 0.55},
        ),
        FaultSpec(
            fault_id="unknown_hysteresis",
            error_class=ErrorClass.UNKNOWN,
            true_hypothesis_id="H7",
            unknown_mechanism=UnknownMechanismKind.HYSTERESIS,
            unknown_strength=1.5,
        ),
    )


def generate_axiom_diagbench(
    config: BenchmarkConfig,
    output_dir: Path | None = None,
) -> tuple[list[BenchmarkEpisodeRecord], list[DatasetManifest]]:
    """Generate deterministic AXIOM-DiagBench Alpha episodes with leakage-checked splits."""
    rng = np.random.default_rng(np.random.SeedSequence(config.seed))
    families = (
        SystemFamily.MASS_SPRING_DAMPER,
        SystemFamily.NONLINEAR_PENDULUM,
        SystemFamily.DC_MOTOR,
    )
    excitations = (
        InputKind.STEP,
        InputKind.SINE,
        InputKind.MULTI_SINE,
        InputKind.CHIRP,
        InputKind.PRBS,
    )
    faults = _default_fault_catalogue()

    records: list[BenchmarkEpisodeRecord] = []
    manifests: list[DatasetManifest] = []

    for idx in range(config.n_episodes):
        ep_seed = int(rng.integers(0, 2**31 - 1))
        family = families[idx % len(families)]
        fault = faults[(idx // len(families)) % len(faults)]
        exc_kind = excitations[(idx // (len(families) * len(faults))) % len(excitations)]
        noise_std = config.noise_levels[idx % len(config.noise_levels)]

        # Assign split strictly at episode + parameter-config level
        if fault.error_class == ErrorClass.UNKNOWN:
            split = SplitName.TEST_OPEN_SET
            param_scale = 1.0
        else:
            bucket = idx % 10
            if bucket < 5:
                split = SplitName.TRAIN
                param_scale = 1.0
            elif bucket < 7:
                split = SplitName.CAL_CONFORMAL
                param_scale = 1.0
            elif bucket == 7:
                split = SplitName.VAL
                param_scale = 1.0
            elif bucket == 8:
                split = SplitName.TEST_IN_DIST
                param_scale = 1.0
            else:
                split = SplitName.TEST_HELDOUT_PARAMS
                param_scale = 1.35  # Distinct held-out physical configuration

        base_ov: dict[str, float] = {}
        if param_scale != 1.0:
            if family == SystemFamily.MASS_SPRING_DAMPER:
                base_ov = {"m": 2.0 * param_scale, "k": 8.0 * param_scale}
            elif family == SystemFamily.NONLINEAR_PENDULUM:
                base_ov = {"m": 1.5 * param_scale, "L": 0.8 * param_scale}
            else:
                base_ov = {"J": 0.02 * param_scale, "Ra": 2.0 * param_scale}

        # Adapt fault overrides per family so parameter names always match
        adjusted_overrides = dict(fault.parameter_overrides)
        if family == SystemFamily.DC_MOTOR and "c" in adjusted_overrides:
            adjusted_overrides["b"] = adjusted_overrides.pop("c") * 0.08

        eff_fault = fault.model_copy(update={"parameter_overrides": adjusted_overrides})
        episode_id = f"diagbench_ep_{idx:04d}"

        should_simulate = output_dir is not None and (
            config.write_parquet_limit is None or idx < config.write_parquet_limit
        )

        if should_simulate and output_dir is not None:
            ep = simulate_faulted_episode(
                family,
                eff_fault,
                excitation=ExcitationSpec(
                    kind=exc_kind,
                    amplitude=2.5,
                    duration_s=config.duration_s,
                    seed=ep_seed,
                ),
                t_span=(0.0, config.duration_s),
                dt=config.dt,
                base_parameter_overrides=base_ov,
                default_sensor=SensorConfig(noise_std=noise_std),
                seed=ep_seed,
                experiment_id=episode_id,
            )
            pq_path = output_dir / split.value / f"{episode_id}.parquet"
            sys_fam = get_system_family(family)
            manifest = write_trajectory_parquet(
                ep.result,
                pq_path,
                dataset_id=episode_id,
                source="AXIOM-DiagBench-Alpha",
                physical_units={
                    "time": "s",
                    "position": sys_fam.position_unit,
                    "velocity": sys_fam.velocity_unit,
                    "input_force": sys_fam.input_unit,
                },
                sampling_frequency_hz=1.0 / config.dt,
                noise_assumptions=f"Gaussian iid sigma={noise_std}",
                split=split.value,
                ground_truth_diagnosis={
                    "error_class": eff_fault.error_class.value,
                    "hypothesis_id": eff_fault.true_hypothesis_id,
                },
            )
            manifests.append(manifest)
            param_hash = ep.parameter_config_hash
            param_cfg = ep.result.parameter_config
            model_id = ep.result.model_id
            pq_str = str(pq_path)
            sha_pq = manifest.sha256_parquet
        else:
            from axiomforge_engine.faults import build_faulted_spec

            spec = build_faulted_spec(family, eff_fault, base_parameter_overrides=base_ov)
            param_hash = spec.model_sha256()[:16]
            param_cfg = spec.nominal_parameters()
            model_id = spec.model_id
            pq_str = None
            sha_pq = None

        records.append(
            BenchmarkEpisodeRecord(
                episode_id=episode_id,
                model_id=model_id,
                family=family.value,
                parameter_config_hash=param_hash,
                parameter_config=param_cfg,
                fault_id=eff_fault.fault_id,
                error_class=eff_fault.error_class.value,
                ground_truth_hypothesis=eff_fault.true_hypothesis_id,
                noise_std=noise_std,
                excitation_kind=exc_kind.value,
                sampling_rate_hz=1.0 / config.dt,
                seed=ep_seed,
                split=split,
                parquet_path=pq_str,
                sha256_parquet=sha_pq,
            )
        )

    verify_no_split_leakage(records)
    return records, manifests
