#!/usr/bin/env bash
# Setup the face_recognition PostgreSQL database.
# Assumes PostgreSQL is installed and the current user has create-db privileges.

set -euo pipefail

DB_NAME="face_recognition"

echo "==> Creating database '${DB_NAME}' (if not exists)..."
sudo -u postgres psql -tc \
  "SELECT 1 FROM pg_database WHERE datname = '${DB_NAME}';" \
  | grep -q 1 \
  || sudo -u postgres createdb "${DB_NAME}"

echo "==> Granting all privileges on '${DB_NAME}' to user '${USER}'..."
sudo -u postgres psql -c \
  "GRANT ALL PRIVILEGES ON DATABASE ${DB_NAME} TO ${USER};"

echo "[OK] Database '${DB_NAME}' is ready."