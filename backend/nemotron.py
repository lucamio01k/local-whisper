"""Official native CLI adapter. Only explicit local model paths; no ASR stage."""
import json
import os
import re
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from backend.nemotron_assets import availability
from backend.quality import valid_interval
from backend.diarization_resources import MemoryWatch,policy,INTERVAL

# v0.2.0 BackendManager uses Params::n_threads=4; standalone ABI/CLI has no override.
NATIVE_CPU_THREADS = 4


def doctor():
    state=availability(True)
    if not state['available']: raise RuntimeError(state['reason'])
    r=subprocess.run([state['binary'],'--json','doctor'],capture_output=True,text=True,timeout=25,check=True)
    return json.loads(r.stdout)


def resolve_device(requested, capabilities):
    metal=capabilities.get('features',{}).get('backend_metal') and capabilities.get('accelerator_available')
    if requested in ('mps','metal') and not metal: raise RuntimeError('Metal Nemotron non disponibile; nessun fallback per device esplicito')
    return 'metal' if requested in ('mps','metal') or requested=='auto' and metal else 'cpu'


def parse_segments(data,duration):
    if not isinstance(data.get('segments'),list): raise ValueError('Output Nemotron privo di segments')
    turns=[]
    for s in data['segments']:
        if not valid_interval(s) or s['end']>duration+.02: raise ValueError('Intervallo Nemotron non valido/fuori audio')
        speaker=s.get('speaker')
        if type(speaker) is not int or not 1<=speaker<=8: raise ValueError('Speaker Nemotron fuori capacità 1–8')
        turns.append((s['start'],s['end'],f'nemotron_{speaker}'))
    return sorted(turns)


def infer(audio_path, device='auto', progress=None, deadline=None):
    state=availability(True)
    if not state['available']: raise RuntimeError(state['reason'])
    requested_threads=int(os.environ.get('LOCAL_WHISPER_LAB_THREADS','2'))
    # A caller must explicitly authorize native runtime's fixed thread count.
    allowed=int(os.environ.get('LOCAL_WHISPER_NEMOTRON_CPU_THREADS','2'))
    if NATIVE_CPU_THREADS>allowed:
        raise RuntimeError('Runtime NVIDIA v0.2.0 richiede 4 thread CPU interni non configurabili; limite autorizzato 2. Benchmark non avviato.')
    watch=MemoryWatch(policy('nemotron-3'));watch.require_monitor()
    if progress: progress.report('loading')
    effective=device if device in ('cpu','metal') else resolve_device(device,doctor())
    started=time.monotonic(); proc=None; peak=0
    with wave.open(str(audio_path),'rb') as f: duration=f.getnframes()/f.getframerate()
    with tempfile.TemporaryDirectory(prefix='nemotron-diar-') as tmp:
        output=Path(tmp)/'turns.json'; log=Path(tmp)/'native.log'
        command=[state['binary'],'diarize',str(audio_path),'--model',state['model_path'],
                 '--device',effective,'--preset','v3-offline','--format','json','--output',str(output),'--concurrency','1','--no-batching','--verbose']
        try:
            with log.open('w') as handle:
                proc=subprocess.Popen(command,stdout=handle,stderr=handle,env={**os.environ,'OMP_NUM_THREADS':str(requested_threads),
                    'VECLIB_MAXIMUM_THREADS':str(requested_threads),'NEMO_SPEECH_MODEL_DIR':str(Path(state['model_path']).parent)},start_new_session=False)
                if progress: progress.report('segmentation')
                while proc.poll() is None:
                    watch.observe(os.getpid())
                    if time.monotonic()> (deadline or started+1800): raise TimeoutError('Deadline Nemotron raggiunta')
                    time.sleep(INTERVAL)
            raw_log=log.read_text(errors='replace')
            if proc.returncode or not output.exists(): raise RuntimeError('Runtime Nemotron fallito: '+raw_log[-2000:])
            native=json.loads(output.read_text()); turns=parse_segments(native,duration)
            # Native wall timer includes loading when no separate timing is emitted.
            loading=re.search(r'(?:load(?:ing)?(?:_ms| time)?)[^\d\n]*([\d.]+)\s*ms',raw_log,re.I)
            load=float(loading[1])/1000 if loading else None
            return {'standard':turns,'exclusive':None,'model':state['model'],'device':effective,
                    'load_seconds':load,'inference_seconds':time.monotonic()-started-load if load is not None else None,
                    'total_seconds':time.monotonic()-started,**watch.summary(),
                    'native_output':native,'runtime_log':raw_log[-20000:],'identity':state,
                    'cpu_threads_requested':requested_threads,'cpu_threads_native':NATIVE_CPU_THREADS,
                    'preset':'v3-offline','state_policy':'one process/file; state kept across internal chunks'}
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=3)
                except subprocess.TimeoutExpired: proc.kill();proc.wait(timeout=3)
