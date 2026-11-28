FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /sandbox

COPY packages/engine /sandbox/packages/engine
RUN pip install --no-cache-dir /sandbox/packages/engine && \
    useradd --create-home --shell /usr/sbin/nologin sandboxuser

USER sandboxuser
ENTRYPOINT ["python", "-m", "axiomforge_engine"]
