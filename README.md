# AXIOMFORGE

**Physical Model Intelligence** — A Confounding-Aware Diagnostic Investigation (**CADI**) platform that investigates why a physical simulation disagrees with observations from a reference system.

> **Important Positioning & Safety Notice**
> - AXIOMFORGE is **not** a general physics simulator; it is a diagnostic system for investigating simulation reliability.
> - Bayesian calibration, model discrepancy analysis, system identification, active fault diagnosis, equation discovery, and Bayesian experimental design already exist. AXIOMFORGE's contribution is the **combined CADI method**: joint structural, parametric, and observational explanations; experiment selection via expected reduction in diagnostic decision risk; explicit non-identifiability reporting; open-set rejection of inadequate candidate models; and reproducible regression tests for every discovered discrepancy.
> - Reports always distinguish an **experimentally verified cause** from a **plausible explanation**.
> - AXIOMFORGE is **not certified for safety-critical control** and **never auto-replaces** a production model without explicit human review.

## Monorepo Layout
- `packages/engine`: Standalone pure-Python scientific engine (`axiomforge_engine`)
- `packages/eval`: Evaluation, baselines, ablations, statistics, and reporting (`axiomforge_eval`)
- `apps/backend`: FastAPI modular-monolith API and Celery workers (`axiomforge_api`)
- `apps/frontend`: React + TypeScript + Tailwind UI
- `configs/`: Versioned configuration for models, benchmarks, inference, and experiments
- `datasets/`: Synthetic (`AXIOM-DiagBench`) and external benchmark datasets + manifests
- `research/`: Reproducible research scripts, ablation outputs, and reports
- `tests/`: `unit`, `integration`, `scientific`, `security`, and `e2e` suites
- `docs/`: Architecture, scientific methodology, API, security, and deployment docs
- `infra/`: Dockerfiles and `compose.yaml` for the full local stack

## Quick Start (Docker Stack)
```bash
cp .env.example .env
./scripts/boot.sh    # or .\scripts\boot.ps1 on Windows
```
