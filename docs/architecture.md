# AXIOMFORGE Architecture

AXIOMFORGE uses a **modular-monolith** architecture with strict separation between the pure-Python scientific engine and the web/infrastructure layer:

- `axiomforge_engine`: Pure Python + NumPy/SciPy/PyArrow/NumPyro. Zero imports from FastAPI, SQLAlchemy, Celery, Redis, or S3 clients.
- `axiomforge_eval`: Benchmarks, baselines, ablations, and statistical testing built strictly on top of `axiomforge_engine`.
- `axiomforge_api`: FastAPI `/api/v1` modular monolith + PostgreSQL metadata/provenance + MinIO/S3 Parquet storage + Celery/Redis async workers + isolated `sim-sandbox` containers.
- `frontend`: React + TypeScript + Tailwind + Plotly + Three.js (`Physical Model Intelligence`).
