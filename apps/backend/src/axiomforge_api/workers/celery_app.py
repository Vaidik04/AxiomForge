"""Celery worker application and system tasks."""

from celery import Celery

from axiomforge_api.core.config import get_settings

settings = get_settings()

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
)


@celery_app.task(name="system.ping")
def ping() -> dict[str, str]:
    """Smoke-test task confirming worker responsiveness."""
    return {"status": "pong"}
