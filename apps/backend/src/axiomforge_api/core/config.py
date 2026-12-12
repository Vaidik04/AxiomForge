"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEV_DEFAULT_SECRET = "dev-only-override-via-env"


class Settings(BaseSettings):
    """Typed runtime settings for API and worker processes."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    axiomforge_env: str = "development"
    axiomforge_log_level: str = "INFO"
    axiomforge_secret_key: str = _DEV_DEFAULT_SECRET
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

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

    # Hardened simulation resource limits
    sim_max_duration_s: float = 120.0
    sim_max_solver_steps: int = 200_000
    sim_max_experiments_per_run: int = 25
    sim_wall_timeout_s: float = 60.0

    @model_validator(mode="after")
    def _enforce_production_secrets(self) -> "Settings":
        if self.axiomforge_env.lower() == "production" and (
            self.axiomforge_secret_key == _DEV_DEFAULT_SECRET
            or len(self.axiomforge_secret_key) < 32
        ):
            raise ValueError(
                "AXIOMFORGE_SECRET_KEY must be overridden with >= 32 characters in production."
            )
        return self

    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
