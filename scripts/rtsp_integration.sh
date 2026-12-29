#!/usr/bin/env bash
# Reads a real RTSP stream, stops the publisher, starts it again, and requires frames to resume.
set -euo pipefail
cd "$(dirname "$0")/.."

cleanup() {
  status=$?
  if [ "$status" -ne 0 ]; then
    docker compose logs --no-color --tail 60 || true
  fi
  docker compose down --volumes --remove-orphans >/dev/null 2>&1 || true
  exit "$status"
}
trap cleanup EXIT

docker compose build clip
docker compose up --detach

echo "Waiting for the first frames"
for _ in $(seq 1 60); do
  if docker compose logs --no-color checker | grep -q BASELINE_OK; then
    ready=1
    break
  fi
  sleep 1
done
[ "${ready:-0}" = 1 ] || { echo "No baseline frames arrived"; exit 1; }

echo "Stopping the publisher"
docker compose stop --timeout 2 publisher
sleep 5
echo "Starting the publisher"
docker compose start publisher

code=$(docker wait "$(docker compose ps --all --quiet checker)")
docker compose logs --no-color --no-log-prefix checker
[ "$code" = 0 ] || { echo "RTSP check failed with exit code $code"; exit 1; }
echo "RTSP recovery verified"
