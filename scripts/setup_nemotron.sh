#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "$(git -C "$ROOT" branch --show-current)" != benchmark-lab ]]; then
  printf 'Richiesto branch benchmark-lab. Nessun download.\n' >&2; exit 1
fi
cd "$ROOT"
exec "$ROOT/.venv/bin/python" -m backend.nemotron_assets
