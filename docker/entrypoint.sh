#!/bin/sh
set -e

echo "Running database migrations..."
alembic upgrade head

echo "Ingesting SOP fixtures..."
python scripts/ingest_sops.py

echo "Generating video fixture clips (idempotent)..."
python scripts/generate_fixture_clips.py

exec "$@"
