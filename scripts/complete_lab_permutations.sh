#!/usr/bin/env bash
# Complete only failed calibration diagnostics; never rerun/tune held-out results.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CAMPAIGN_ID="${1:?Usage: complete_lab_permutations.sh CAMPAIGN_ID}"
if [[ "$(git -C "$ROOT" branch --show-current)" != "benchmark-lab" ]]; then
  printf 'Richiesto branch benchmark-lab.\n' >&2; exit 1
fi
"$ROOT/.venv/bin/python" "$ROOT/scripts/check_lab_idle.py"
cd "$ROOT"
export LOCAL_WHISPER_LAB_WORKER=1
export MPLCONFIGDIR="$ROOT/lab-data/cache/mpl"
export LOCAL_WHISPER_LAYA_PATH="${LOCAL_WHISPER_LAYA_PATH:-$ROOT/models_cache/lab/laya-multilingual}"
export LOCAL_WHISPER_SEMANTIC_PYTHON="${LOCAL_WHISPER_SEMANTIC_PYTHON:-$ROOT/.venv-lab/bin/python}"
"$ROOT/.venv/bin/python" - "$CAMPAIGN_ID" <<'PY'
import copy,json,os,sys,time
from datetime import datetime,timezone
from backend import main,lab,lab_campaign as campaign
from backend.lab_sources import heavy_gate
from backend.lab_permutation import supervise_permutations
id=sys.argv[1];root=lab.LAB_DIR;r=campaign.read(root,id)
if r['status'] not in ('done','partial'): raise SystemExit('Campaign must be inactive and completed/partial')
if (r.get('permutations') or {}).get('status')=='done': raise SystemExit('Permutation diagnostics already completed')
folder=campaign.path(root,id)/'permutations'
request=json.loads((folder/'request.json').read_text())
start=datetime.fromisoformat(r['started_at'])
phase4=next(p for p in reversed(r['phases']) if p['number']==4)
remaining=min(r['budget_seconds']-(datetime.now(timezone.utc)-start).total_seconds(),
              phase4['budget_seconds']-(datetime.now(timezone.utc)-datetime.fromisoformat(phase4['started_at'])).total_seconds())
if remaining<=0: raise SystemExit('Original campaign/phase budget exhausted; no worker launched')
deadline=time.monotonic()+remaining;job={'id':'campaign-'+id,'cancel_requested':False}
before=copy.deepcopy(r.get('permutations'));old_status=r['status'];repair_started=time.monotonic()
with heavy_gate(root,job,job['id']) as acquired:
    if not acquired: raise SystemExit('Canceled before diagnostics')
    if time.monotonic()>=deadline: raise SystemExit('Original budget exhausted while waiting for gate')
    r.update(status='running',owner_pid=os.getpid());campaign.save(root,r)
    campaign.update_progress(root,id,phase=4,activity='Completamento diagnostica permutazioni',run_id=None,clip=None,variant=None,
                             cases_completed=0,cases_total=2*sum(len(i['input']['candidates'])>=2 for i in request['items']),paired_clips=0,clips_total=0)
    try:
        result=supervise_permutations(request['items'],folder,main,job,deadline)
        r['permutations']=result;r['status']=old_status
        campaign.update_progress(root,id,cases_completed=sum(row['status']=='done' for row in result['rows']))
    except Exception as exc:
        r.update(status='canceled' if job.get('cancel_requested') else 'partial',error=str(exc))
    finally:
        r.setdefault('diagnostic_repairs',[]).append({'kind':'permutations','previous':before,'seconds':time.monotonic()-repair_started,
             'reason':'Use existing isolated semantic interpreter; no scoring/configuration changes'})
        r.update(finished_at=campaign.now(),elapsed_seconds=(datetime.now(timezone.utc)-start).total_seconds())
        r['cancel_requested']=campaign.read(root,id).get('cancel_requested',False)
        campaign.save(root,r);campaign.update_progress(root,id,worker_status='idle',activity='Campagna '+r['status'])
print(json.dumps({'status':r['status'],'permutations':r.get('permutations'),'elapsed_seconds':r['elapsed_seconds']},indent=2))
PY
