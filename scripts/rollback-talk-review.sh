#!/usr/bin/env bash
# Restores application images and environment; keeps current database.
set -euo pipefail
backup="${1:?Usage: bash rollback-talk-review.sh BACKUP_DIRECTORY}"
test -s "$backup/compose.rollback.json"
test -s "$backup/images.tar"
project=$(cat "$backup/project")
checkout=$(cat "$backup/checkout-path")
cd "$checkout"
sudo docker image load -i "$backup/images.tar"
sudo docker compose -p "$project" -f "$backup/compose.rollback.json" --profile talk \
  stop -t 180 api worker talk
sudo docker compose -p "$project" -f "$backup/compose.rollback.json" --profile talk \
  up -d --no-deps --no-build --pull never api worker talk
sudo docker compose -p "$project" -f "$backup/compose.rollback.json" --profile talk ps
curl --fail --silent --show-error --retry 12 --retry-connrefused --retry-delay 5 \
  http://127.0.0.1:8000/health/ready
