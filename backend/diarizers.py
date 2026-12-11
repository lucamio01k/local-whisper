"""Shared diarization capabilities. Importing this module never loads models."""
MODELS = {'community-1':'pyannote/speaker-diarization-community-1',
          '3.1':'pyannote/speaker-diarization-3.1','nemotron-3':'nvidia/Nemotron-3-Diarization'}


def validate(model, expected=None, minimum=None, maximum=None):
    if model not in MODELS: raise ValueError('Modello diarizzazione non valido')
    if model=='nemotron-3' and any(v is not None for v in (expected,minimum,maximum)):
        raise ValueError('Nemotron 3 supporta solo conteggio automatico, massimo 8 speaker; rimuovere numero/min/max')


def ensure_ready(model):
    if model=='nemotron-3':
        from backend.nemotron_assets import availability
        assets=availability(True)
        if not assets['available']: raise ValueError(assets['reason'])
        state=next(d for d in catalog() if d['id']==model)
        if not state['available']: raise ValueError(state['reason'])


def catalog():
    import os
    from backend.diarization_resources import policy
    from backend.nemotron_assets import availability
    from backend.lab_readiness import community_available
    from backend.lab_models import diarizer31_available
    state=availability()
    if state['available'] and int(os.environ.get('LOCAL_WHISPER_NEMOTRON_CPU_THREADS','2'))<4:
        state.update(available=False,reason='Runtime NVIDIA usa 4 thread CPU interni; limite autorizzato 2. Inferenza bloccata.')
    return [{'id':key,'label':{'community-1':'Community-1','3.1':'Speaker diarization 3.1','nemotron-3':'Nemotron 3 · sperimentale'}[key],
             'experimental':key=='nemotron-3','available':state['available'] if key=='nemotron-3' else community_available() if key=='community-1' else diarizer31_available(),
             'reason':state['reason'] if key=='nemotron-3' else None,'max_speakers':8 if key=='nemotron-3' else None,
             'manual_speaker_count':key!='nemotron-3','acoustic_refiner':key=='community-1',
             'resource_policy':policy(key) if key=='nemotron-3' else None,
             'cpu_threads_authorized':int(os.environ.get('LOCAL_WHISPER_NEMOTRON_CPU_THREADS','2')) if key=='nemotron-3' else None,
             'devices':['auto','cpu','mps']} for key in MODELS]
