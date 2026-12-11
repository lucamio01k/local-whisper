#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "$(git -C "$ROOT" branch --show-current)" != "benchmark-lab" ]]; then
  printf 'Richiesto branch benchmark-lab.\n' >&2; exit 1
fi
"$ROOT/.venv/bin/python" "$ROOT/scripts/check_lab_idle.py"
"$ROOT/.venv/bin/python" - "$1" <<'PY'
import json,sys,urllib.request
campaign_id=sys.argv[1]
if len(campaign_id)!=32 or any(c not in '0123456789abcdef' for c in campaign_id): raise SystemExit('Invalid campaign ID')
with urllib.request.urlopen('http://127.0.0.1:8000/api/lab/campaigns/'+campaign_id+'/readiness',timeout=60) as response:
    result=json.load(response)
print(json.dumps(result,indent=2))
raise SystemExit(0 if result['ready'] else 1)
PY
