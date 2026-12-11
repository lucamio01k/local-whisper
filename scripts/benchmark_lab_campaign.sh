#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" != --execute || -z "${2:-}" ]]; then
  printf 'Avvio esplicito: %s --execute CAMPAIGN_ID\n' "$0" >&2
  exit 1
fi
CAMPAIGN_ID="$2"
shift 2
exec "$ROOT/scripts/benchmark_lab.sh" campaign --id "$CAMPAIGN_ID" --execute "$@"
