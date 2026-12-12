"""Celery worker application, hardened timeouts, and CADI background tasks."""

from __future__ import annotations

from celery import Celery
from celery.exceptions import SoftTimeLimitExceeded

from axiomforge_api.core.config import get_settings
from axiomforge_api.core.telemetry import get_structured_logger, log_structured, telemetry
from axiomforge_api.db.models import AsyncJob
from axiomforge_api.db.session import SessionLocal

settings = get_settings()
_logger = get_structured_logger("axiomforge.worker")

celery_app = Celery(
    "axiomforge_worker",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_soft_time_limit=int(settings.sim_wall_timeout_s),
    task_time_limit=int(settings.sim_wall_timeout_s) + 15,
)


@celery_app.task(name="system.ping", autoretry_for=(Exception,), max_retries=2)
def ping() -> dict[str, str]:
    """Idempotent smoke-test task confirming worker responsiveness."""
    return {"status": "pong"}


@celery_app.task(name="cadi.track_job_progress")
def track_job_progress(
    job_id: str, progress_pct: int, status: str = "running"
) -> dict[str, object]:
    """Idempotently update AsyncJob progress with timeout and failure telemetry."""
    db = SessionLocal()
    try:
        job = db.get(AsyncJob, job_id)
        if job is None:
            return {"job_id": job_id, "updated": False}
        if job.status == "cancelled":
            return {"job_id": job_id, "status": "cancelled", "updated": False}
        job.progress_pct = max(0, min(100, progress_pct))
        job.status = status
        db.commit()
        return {"job_id": job_id, "status": job.status, "progress_pct": job.progress_pct}
    except SoftTimeLimitExceeded:
        telemetry.worker_failures_total += 1
        log_structured(_logger, "worker.timeout", job_id=job_id)
        raise
    except Exception as exc:
        telemetry.worker_failures_total += 1
        log_structured(_logger, "worker.error", job_id=job_id, error=type(exc).__name__)
        raise
    finally:
        db.close()


def check_worker_health() -> dict[str, object]:
    """Inspect active Celery workers via broker control ping."""
    try:
        replies = celery_app.control.ping(timeout=1.0)
        return {"workers_online": len(replies), "healthy": len(replies) > 0}
    except Exception as exc:
        return {"workers_online": 0, "healthy": False, "detail": type(exc).__name__}
