"""Object storage adapter for Parquet trajectories (S3/MinIO with local fallback)."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import boto3
import pyarrow as pa
import pyarrow.parquet as pq
from botocore.exceptions import BotoCoreError, ClientError

from axiomforge_api.core.config import Settings
from axiomforge_api.core.security import create_signed_token


class ObjectStorage:
    """Stores bulk Parquet arrays outside PostgreSQL and issues signed download tokens."""

    def __init__(self, settings: Settings, local_fallback_dir: Path | None = None) -> None:
        self.settings = settings
        self.local_dir = local_fallback_dir or Path("datasets/.object_cache")

    def put_parquet(self, key: str, table: pa.Table) -> str:
        """Write Arrow table as Parquet and return SHA-256 checksum."""
        buf = io.BytesIO()
        pq.write_table(table, buf, compression="snappy")
        raw = buf.getvalue()
        checksum = hashlib.sha256(raw).hexdigest()

        try:
            s3 = boto3.client(
                "s3",
                endpoint_url=self.settings.s3_endpoint_url,
                aws_access_key_id=self.settings.s3_access_key_id,
                aws_secret_access_key=self.settings.s3_secret_access_key,
                region_name=self.settings.s3_region,
            )
            s3.put_object(Bucket=self.settings.s3_bucket_name, Key=key, Body=raw)
        except (BotoCoreError, ClientError):
            dest = self.local_dir / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)

        return checksum

    def get_raw_bytes(self, key: str) -> bytes:
        """Load raw Parquet bytes from S3/MinIO or local fallback."""
        try:
            s3 = boto3.client(
                "s3",
                endpoint_url=self.settings.s3_endpoint_url,
                aws_access_key_id=self.settings.s3_access_key_id,
                aws_secret_access_key=self.settings.s3_secret_access_key,
                region_name=self.settings.s3_region,
            )
            obj = s3.get_object(Bucket=self.settings.s3_bucket_name, Key=key)
            return bytes(obj["Body"].read())
        except (BotoCoreError, ClientError):
            path = self.local_dir / key
            if not path.exists():
                raise FileNotFoundError(f"Object '{key}' not found in storage.") from None
            return path.read_bytes()

    def get_parquet_table(self, key: str) -> pa.Table:
        """Load Parquet table from S3/MinIO or local fallback."""
        return pq.read_table(io.BytesIO(self.get_raw_bytes(key)))

    def create_signed_download_url(self, key: str, *, ttl_seconds: int = 300) -> str:
        """Return a time-limited signed URL for downloading a Parquet artifact."""
        token = create_signed_token({"key": key}, ttl_seconds=ttl_seconds)
        return f"/api/v1/datasets/download?token={token}"
