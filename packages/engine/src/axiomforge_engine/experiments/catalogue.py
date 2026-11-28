"""Candidate experiment catalogue with physical feasibility constraints and cost model."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from axiomforge_engine.simulation import ExcitationSpec, InputKind
from axiomforge_engine.systems import SystemFamily


class FeasibilityConstraints(BaseModel):
    """Physical and operational limits for candidate experiments."""

    model_config = ConfigDict(frozen=True)

    max_amplitude: float = 8.0
    max_duration_s: float = 8.0
    max_cost: float = 10.0


class CandidateExperiment(BaseModel):
    """A single executable experiment in the finite design catalogue."""

    model_config = ConfigDict(frozen=True)

    experiment_id: str
    description: str
    excitation: ExcitationSpec
    t_span: tuple[float, float] = (0.0, 4.0)
    dt: float = 0.02
    initial_conditions: dict[str, float] | None = None
    cost: float = 1.0


def build_candidate_catalogue(
    family: SystemFamily,
    *,
    constraints: FeasibilityConstraints | None = None,
) -> list[CandidateExperiment]:
    """Construct the feasible finite catalogue of discriminating experiments."""
    limits = constraints or FeasibilityConstraints()
    vel_state = "v" if family == SystemFamily.MASS_SPRING_DAMPER else "omega"
    amp_scale = 2.0 if family == SystemFamily.DC_MOTOR else 1.0

    raw: list[CandidateExperiment] = [
        CandidateExperiment(
            experiment_id="step_low",
            description="Low-amplitude step highlighting static/Coulomb friction threshold",
            excitation=ExcitationSpec(kind=InputKind.STEP, amplitude=1.2 * amp_scale, t_start=0.2),
            t_span=(0.0, 4.0),
            dt=0.02,
            cost=0.8,
        ),
        CandidateExperiment(
            experiment_id="step_high",
            description="High-amplitude step exciting large displacement and velocity",
            excitation=ExcitationSpec(kind=InputKind.STEP, amplitude=4.5 * amp_scale, t_start=0.2),
            t_span=(0.0, 4.0),
            dt=0.02,
            cost=1.2,
        ),
        CandidateExperiment(
            experiment_id="impulse_pulse",
            description="Short impulse-like pulse probing transient bandwidth and lag",
            excitation=ExcitationSpec(
                kind=InputKind.IMPULSE_PULSE,
                amplitude=3.0 * amp_scale,
                pulse_center_s=0.4,
                pulse_width_s=0.06,
            ),
            t_span=(0.0, 4.0),
            dt=0.02,
            cost=0.9,
        ),
        CandidateExperiment(
            experiment_id="free_decay_init_vel",
            description="Zero-input free decay from initial velocity (reveals Coulomb stick-slip)",
            excitation=ExcitationSpec(kind=InputKind.ZERO),
            t_span=(0.0, 4.0),
            dt=0.02,
            initial_conditions={vel_state: 1.8},
            cost=0.7,
        ),
        CandidateExperiment(
            experiment_id="sine_high_amp",
            description="High-amplitude sinusoid separating linear damping from nonlinear terms",
            excitation=ExcitationSpec(
                kind=InputKind.SINE, amplitude=4.5 * amp_scale, frequency_hz=1.2
            ),
            t_span=(0.0, 4.0),
            dt=0.02,
            cost=1.1,
        ),
        CandidateExperiment(
            experiment_id="multi_sine",
            description="Multi-frequency sine probing broadband nonlinearities",
            excitation=ExcitationSpec(
                kind=InputKind.MULTI_SINE,
                amplitude=3.5 * amp_scale,
                frequencies_hz=(0.4, 1.3, 2.8),
                seed=17,
            ),
            t_span=(0.0, 4.0),
            dt=0.02,
            cost=1.3,
        ),
        CandidateExperiment(
            experiment_id="chirp_wide",
            description="Frequency-sweep chirp separating actuator lag, delay, and resonance",
            excitation=ExcitationSpec(
                kind=InputKind.CHIRP,
                amplitude=3.5 * amp_scale,
                frequency_hz=0.3,
                f_end_hz=3.5,
                duration_s=4.0,
            ),
            t_span=(0.0, 4.0),
            dt=0.02,
            cost=1.5,
        ),
        CandidateExperiment(
            experiment_id="prbs_broadband",
            description="Pseudorandom binary sequence for rich transient identification",
            excitation=ExcitationSpec(
                kind=InputKind.PRBS,
                amplitude=3.0 * amp_scale,
                prbs_step_s=0.25,
                duration_s=4.0,
                seed=23,
            ),
            t_span=(0.0, 4.0),
            dt=0.02,
            cost=1.4,
        ),
    ]

    feasible: list[CandidateExperiment] = []
    for cand in raw:
        dur = cand.t_span[1] - cand.t_span[0]
        if (
            cand.excitation.amplitude <= limits.max_amplitude
            and dur <= limits.max_duration_s
            and cand.cost <= limits.max_cost
        ):
            feasible.append(cand)
    return feasible
