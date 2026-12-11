#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/lab_resources.sh"
if [[ "$(git -C "$ROOT" branch --show-current)" != benchmark-lab ]]; then
  printf 'Branch benchmark-lab richiesto. Nessun avvio.\n' >&2; exit 1
fi
if [[ "${1:-}" != --execute || -z "${2:-}" ]]; then
  printf 'Avvio: %s --execute CAMPAIGN_ID\n' "$0" >&2; exit 1
fi
"$ROOT/.venv/bin/python" "$ROOT/scripts/check_lab_idle.py"
exec "$ROOT/.venv/bin/python" - "$2" <<'PY'
import json,sys,urllib.request
base='http://127.0.0.1:8000/api/lab/campaigns/'+sys.argv[1]
with urllib.request.urlopen(base,timeout=20) as response: record=json.load(response)
if record['name']!='speaker-assignment-followup-en': raise SystemExit('ID richiede campagna speaker-assignment-followup-en')
request=urllib.request.Request(base+'/start',data=b'{}',headers={'Content-Type':'application/json'},method='POST')
with urllib.request.urlopen(request,timeout=60) as response:
    result=json.load(response)
print(json.dumps({'id':result['id'],'status':result['status'],'url':'http://localhost:5173/lab?campaign='+result['id']}))
PY
