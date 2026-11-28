# Deployment & Local Stack

## Local Development Stack (`infra/compose.yaml`)
Services:
- `postgres` (PostgreSQL 16)
- `redis` (Redis 7)
- `minio` + `minio-init` (S3-compatible object storage + default bucket)
- `backend` (FastAPI + Uvicorn on port `8000`)
- `worker` (Celery worker)
- `frontend` (Vite/React on port `5173`)

Run `./scripts/boot.sh` (Linux/macOS) or `.\scripts\boot.ps1` (Windows) to boot the full stack with one command.

## Observability, Backups & Rollback
- **Telemetry**: `GET /metrics` exposes Prometheus counters (`axiomforge_api_requests_total`, `axiomforge_api_latency_seconds_sum`, `axiomforge_solver_failures_total`, `axiomforge_bayesian_warnings_total`, `axiomforge_worker_failures_total`).
- **Backups & Verified Restore**: Use `scripts/backup_and_restore.py` alongside `pg_dump` to snapshot PostgreSQL and Parquet object storage with SHA-256 verification.
- **Database Rollback**: `alembic downgrade -1` reverts schema migrations cleanly.

## Release Levels
- **Alpha**: Single system (`mass_spring_damper`), injected faults, reproducible `AXIOM-DiagBench`.
- **Beta**: Three system families (`mass_spring_damper`, `nonlinear_pendulum`, `dc_motor`), full CADI active workflow, and React UI.
- **1.0**: Argon2id auth + RBAC + workspace isolation, async Celery/Redis jobs, traceable datasets, conformal open-set gate, regression lab, verified backups, and observability.
