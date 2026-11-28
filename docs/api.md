# AXIOMFORGE API Overview

Versioned REST endpoints live under `/api/v1`:
- `GET /healthz`: Liveness probe.
- `GET /api/v1/health`: Readiness probe checking live PostgreSQL, Redis, and S3 connectivity.

Future phases add: `auth`, `workspaces`, `projects`, `models`, `datasets`, `experiments`, `diagnoses`, `experiment-design`, `repairs`, `regressions`, and `reports`, plus WebSocket job progress streams.
