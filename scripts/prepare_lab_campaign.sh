#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for arg in "$@"; do
  if [[ "$arg" == --execute ]]; then
    printf 'Preparazione senza inferenza. Usa benchmark_lab_campaign.sh per avvio esplicito.\n' >&2
    exit 1
  fi
done
exec "$ROOT/scripts/benchmark_lab.sh" campaign decision-model-en "$@"
