FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY packages/engine /app/packages/engine
COPY apps/backend /app/apps/backend

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir /app/packages/engine /app/apps/backend

RUN useradd --create-home --shell /bin/bash appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "axiomforge_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
