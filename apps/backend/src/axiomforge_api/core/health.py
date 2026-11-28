"""Live infrastructure health probes (database, Redis, S3 object storage)."""

from __future__ import annotations

import boto3
import redis
from botocore.exceptions import BotoCoreError, ClientError
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from axiomforge_api.core.config import Settings
from axiomforge_engine import __version__ as engine_version


class HealthReport(BaseModel):
    """Structured healthcheck response reflecting real dependency probes."""

    status: str
    service: str = "axiomforge-api"
    engine_version: str = engine_version
    db_ok: bool
    redis_ok: bool
    storage_ok: bool


def check_database(database_url: str) -> bool:
    """Execute a lightweight SELECT 1 against PostgreSQL."""
    try:
        connect_args = {} if database_url.startswith("sqlite") else {"connect_timeout": 2}
        engine = create_engine(
            database_url,
            pool_pre_ping=True,
            connect_args=connect_args,
        )
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        engine.dispose()
        return True
    except SQLAlchemyError:
        return False


def check_redis(redis_url: str) -> bool:
    """Ping Redis broker."""
    try:
        client = redis.Redis.from_url(redis_url, socket_connect_timeout=2, socket_timeout=2)
        return bool(client.ping())
    except redis.RedisError:
        return False


def check_storage(settings: Settings) -> bool:
    """Verify configured S3/MinIO bucket is reachable."""
    try:
        s3 = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            aws_access_key_id=settings.s3_access_key_id,
            aws_secret_access_key=settings.s3_secret_access_key,
            region_name=settings.s3_region,
        )
        s3.head_bucket(Bucket=settings.s3_bucket_name)
        return True
    except (BotoCoreError, ClientError):
        return False


def evaluate_health(settings: Settings) -> HealthReport:
    """Run all dependency probes and return honest aggregate status."""
    db_ok = check_database(settings.database_url)
    redis_ok = check_redis(settings.redis_url)
    storage_ok = check_storage(settings)
    overall = "healthy" if (db_ok and redis_ok and storage_ok) else "degraded"
    return HealthReport(
        status=overall,
        db_ok=db_ok,
        redis_ok=redis_ok,
        storage_ok=storage_ok,
    )
