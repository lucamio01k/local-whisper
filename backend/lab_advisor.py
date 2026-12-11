"""Bounded Gemini advice: curated input only, no tools or permission bypass."""
import os
import json
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from backend.lab_storage import atomic_json

MODELS={'protocol':'gemini-3.1-pro-high','calibration':'gemini-3.8-flash-high','final':'gemini-3.1-pro-high'}
INSTRUCTIONS=('Consulente tecnico, sola lettura degli estratti forniti. NON usare strumenti, leggere altri file, '
              'scrivere/modificare, eseguire comandi, benchmark o download. Nessuna credenziale/configurazione '
              'personale. Rispondi direttamente in italiano, massimo 700 parole: rischi concreti, controlli mancanti, '
              'raccomandazioni verificabili. Non cambiare criteri dopo valutazione. Nessuna domanda di approvazione.\n')


def redact(text):
    return re.sub(r'\bhf_[A-Za-z0-9]+\b','[REDACTED]',text)


def consult(directory,checkpoint,prompt,timeout=120,model=None):
    directory=Path(directory); model=model or MODELS[checkpoint]
    request=INSTRUCTIONS+prompt
    record={'checkpoint':checkpoint,'model':model,'prompt':redact(request),'status':'unavailable',
            'read_mode':'curated excerpts; tools forbidden','recommendations':[]}
    start=time.monotonic(); proc=None
    try:
        with tempfile.TemporaryDirectory(prefix='local-whisper-advisor-') as work:
            proc=subprocess.Popen(['agy','--model',model,'--mode','plan','--sandbox','--print-timeout',f'{max(1,int(timeout))}s',
                                   '--output-format','json','--print',request],cwd=work,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
                                   start_new_session=(os.name=='posix'))
            output,error=proc.communicate(timeout=max(1,timeout))
            record.update(response=redact(output[-100_000:]),error=redact(error[-4000:]),exit_code=proc.returncode)
            try:
                data=json.loads(redact(output))
                record['effective_model']=data.get('model') or data.get('model_name')
                record['structured_response']=data
                record['response']=data.get('response') or redact(output)
            except (ValueError,AttributeError): record['effective_model']=None
            blocked=('no output produced' in output.lower() or 'auto-denied' in output.lower())
            record['status']='done' if proc.returncode==0 and output.strip() and not blocked else 'unavailable'
    except subprocess.TimeoutExpired as exc:
        output=exc.output or ''
        if isinstance(output,bytes): output=output.decode('utf-8',errors='replace')
        record.update(status='timeout',response=redact(output[-100_000:]),error='Advisor timeout; local verification continues')
    except OSError as exc: record['error']=str(exc)
    finally:
        if proc is not None and proc.poll() is None:
            try:
                if os.name=='posix': os.killpg(proc.pid,signal.SIGTERM)
                else: proc.terminate()
                proc.wait(timeout=2)
            except (ProcessLookupError,subprocess.TimeoutExpired):
                try:
                    if os.name=='posix': os.killpg(proc.pid,signal.SIGKILL)
                    else: proc.kill()
                except ProcessLookupError: pass
        record['seconds']=time.monotonic()-start
        atomic_json(directory/(checkpoint+'.json'),record)
    return record
