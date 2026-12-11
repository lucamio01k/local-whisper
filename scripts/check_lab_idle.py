"""Read-only restart guard; never cancels user work."""
import fcntl
import errno
import json
import socket
import sys
import urllib.request
from pathlib import Path

root=Path(__file__).resolve().parents[1]
try:
    root.joinpath('lab-data').mkdir(exist_ok=True)
    with (root/'lab-data/.heavy.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with socket.socket() as probe:
            connected=probe.connect_ex(('127.0.0.1',8000))
            if connected not in (0,errno.ECONNREFUSED): raise OSError(connected,'Controllo porta locale bloccato')
            listening=connected==0
        if listening:
            for endpoint in ('history','lab/runs','lab/campaigns'):
                try:
                    with urllib.request.urlopen('http://127.0.0.1:8000/api/'+endpoint,timeout=15) as response:
                        records=json.load(response)
                except urllib.error.HTTPError as exc:
                    if exc.code==404 and endpoint=='lab/campaigns': continue  # Older server before update.
                    raise
                if any(r.get('status') in ('queued','running','processing','paused','downloading_yt') for r in records):
                    raise RuntimeError('Processi repository attivi/in coda. Riavvio rifiutato; nessun processo arrestato.')
except (OSError,RuntimeError,ValueError) as exc:
    print('Riavvio Lab rifiutato: '+str(exc),file=sys.stderr)
    sys.exit(1)
