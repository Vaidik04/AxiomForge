"""Structured JSON logging and Prometheus-format telemetry counters."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field


@dataclass
class TelemetryRegistry:
    """In-process metrics registry exposed at /metrics."""

    api_requests_total: int = 0
    api_errors_5xx_total: int = 0
    api_latency_seconds_sum: float = 0.0
    solver_failures_total: int = 0
    bayesian_warnings_total: int = 0
    worker_failures_total: int = 0
    extra_counters: dict[str, int] = field(default_factory=dict)

    def render_prometheus(self) -> str:
        lines = [
            "# HELP axiomforge_api_requests_total Total HTTP API requests",
            "# TYPE axiomforge_api_requests_total counter",
            f"axiomforge_api_requests_total {self.api_requests_total}",
            "# HELP axiomforge_api_errors_5xx_total Total HTTP 5xx responses",
            "# TYPE axiomforge_api_errors_5xx_total counter",
            f"axiomforge_api_errors_5xx_total {self.api_errors_5xx_total}",
            "# HELP axiomforge_api_latency_seconds_sum Cumulative HTTP API latency in seconds",
            "# TYPE axiomforge_api_latency_seconds_sum counter",
            f"axiomforge_api_latency_seconds_sum {self.api_latency_seconds_sum:.6f}",
            "# HELP axiomforge_solver_failures_total Total ODE solver failures",
            "# TYPE axiomforge_solver_failures_total counter",
            f"axiomforge_solver_failures_total {self.solver_failures_total}",
            "# HELP axiomforge_bayesian_warnings_total Total MCMC convergence warnings",
            "# TYPE axiomforge_bayesian_warnings_total counter",
            f"axiomforge_bayesian_warnings_total {self.bayesian_warnings_total}",
            "# HELP axiomforge_worker_failures_total Total Celery worker task failures",
            "# TYPE axiomforge_worker_failures_total counter",
            f"axiomforge_worker_failures_total {self.worker_failures_total}",
        ]
        return "\n".join(lines) + "\n"


telemetry = TelemetryRegistry()


def get_structured_logger(name: str) -> logging.Logger:
    """Return a configured logger for structured JSON event emission."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def log_structured(logger: logging.Logger, event: str, **fields: object) -> None:
    """Emit a single-line JSON structured log event."""
    payload = {"ts_unix": round(time.time(), 3), "event": event, **fields}
    logger.info(json.dumps(payload, sort_keys=True, default=str))
