$ErrorActionPreference = "Stop"

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
}

docker compose -f infra/compose.yaml up -d --build
docker compose -f infra/compose.yaml ps
