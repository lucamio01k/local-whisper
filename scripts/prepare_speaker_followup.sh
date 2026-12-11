#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/lab_resources.sh"
if [[ "$(git -C "$ROOT" branch --show-current)" != benchmark-lab ]]; then
  printf 'Branch benchmark-lab richiesto. Nessuna preparazione.\n' >&2; exit 1
fi
for arg in "$@"; do
  if [[ "$arg" == --execute ]]; then printf 'Preparazione senza inferenza.\n' >&2; exit 1; fi
done
cd "$ROOT"
exec "$ROOT/.venv/bin/python" -m backend.lab_cli campaign speaker-assignment-followup-en "$@"
