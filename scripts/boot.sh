#!/usr/bin/env bash
set -euo pipefail

if [ ! -f .env ]; then
  cp .env.example .env
fi

docker compose -f infra/compose.yaml up -d --build
docker compose -f infra/compose.yaml ps
