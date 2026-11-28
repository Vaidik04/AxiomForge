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
