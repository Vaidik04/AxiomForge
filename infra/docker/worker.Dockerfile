FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY packages/engine /app/packages/engine
COPY apps/backend /app/apps/backend

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir /app/packages/engine /app/apps/backend

RUN useradd --create-home --shell /bin/bash workeruser
USER workeruser

CMD ["celery", "-A", "axiomforge_api.workers.celery_app:celery_app", "worker", "--loglevel=info"]
