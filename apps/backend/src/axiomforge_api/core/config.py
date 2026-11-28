"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings for API and worker processes."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    axiomforge_env: str = "development"
    axiomforge_log_level: str = "INFO"
    axiomforge_secret_key: str = "dev-only-override-via-env"

    database_url: str = (
        "postgresql+psycopg://axiomforge:axiomforge_dev_password@localhost:5432/axiomforge"
    )
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    s3_endpoint_url: str = "http://localhost:9000"
    s3_access_key_id: str = "minioadmin"
    s3_secret_access_key: str = "minioadmin_dev_password"
    s3_bucket_name: str = "axiomforge-artifacts"
    s3_region: str = "us-east-1"


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
