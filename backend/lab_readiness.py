"""Offline campaign preflight: inspect assets/dependencies, never load models."""
import importlib.metadata
import os
import shutil
from pathlib import Path
from backend.lab_models import availability, diarizer31_available


def community_available():
    from huggingface_hub import try_to_load_from_cache
    config=try_to_load_from_cache('pyannote/speaker-diarization-community-1','config.yaml')
    if not isinstance(config,str) or not Path(config).is_file(): return False
    directory=Path(config).parent
    return all((directory/name).is_file() for name in ('segmentation/pytorch_model.bin','embedding/pytorch_model.bin',
                                                     'plda/plda.npz','plda/xvec_transform.npz'))


def check(root,id,context):
    from backend.lab_campaign import read
    from backend.lab_dataset import load_dataset
    from backend.storage import digest_file
    record=read(root,id); errors=[]
    if record.get('name')=='diarization-replay-audit-en':
        from backend.lab_replay_audit import readiness
        return readiness(root,record)
    if record.get('name')=='speaker-assignment-followup-en':
        from backend.lab_followup import readiness
        return readiness(root,record)
    if record.get('name')=='diarization-comparison-en':
        from backend.lab_diarization import readiness
        return readiness(root,record)
    for frozen in record['datasets']:
        current,audio,gold=load_dataset(Path(root),frozen['id'])
        reference=Path(root)/'datasets'/frozen['id']/'reference.json'
        if digest_file(audio)!=frozen['audio_sha256'] or digest_file(reference)!=frozen['reference_sha256']:
            errors.append('Campaign audio/reference hash changed')
        if not gold.get('verified') or not gold.get('words') or not gold.get('turns'): errors.append('Insufficient verified speaker reference')
    model=context._whisper_cpp_model_path(record['pipeline']['model'])
    binary=context._whisper_cpp_binary()
    whisper=bool(model and Path(model).is_file() and binary and os.access(binary,os.X_OK))
    laya=availability('laya')['available']
    community=community_available()
    try: pyannote=importlib.metadata.version('pyannote.audio').split('.')[0]=='4'
    except importlib.metadata.PackageNotFoundError: pyannote=False
    tools=bool(shutil.which('ffmpeg') and shutil.which('ffprobe'))
    token=bool(os.environ.get('HF_TOKEN') or context.load_config().get('hf_token'))
    assets={'whisper_cpp':whisper,'laya':laya,'community-1':community,'pyannote_4':pyannote,'ffmpeg_ffprobe':tools,'local_auth_configured':token}
    optional_asr={}
    if record.get('name')=='asr-comparison-en':
        from backend.lab_asr_campaign import asr_assets
        optional_asr=asr_assets(context)
        assets.update({name:optional_asr[name]['available'] for name in ('turbo','v3')})
    errors.extend(f'Missing offline requirement: {name}' for name,available in assets.items() if not available)
    return {'ready':not errors,'requirements':assets,'optional_asr':optional_asr,'optional_3.1':diarizer31_available(),'errors':errors,'models_loaded':False,'downloads':False}
