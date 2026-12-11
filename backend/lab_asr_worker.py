"""Shared diarization and native ASR adapters. Gold never enters model inputs."""
import copy
import time
from collections import Counter
from backend.quality import valid_interval, assign_speakers
from backend.lab_metrics import normalized
from backend.lab_suite import read_snapshot


def timestamp_diagnostics(segments,duration):
    counts=Counter(); cases=[]; total=valid=0; previous=None
    for s in segments:
        words=s.get('words') or []
        mismatch=normalized(s.get('text','')) != [t for w in words for t in normalized(w.get('word',''))]
        segment_issues=[]
        if mismatch: counts['text_word_mismatch']+=1;segment_issues.append('text_word_mismatch')
        if not words: counts['missing_words']+=1;segment_issues.append('missing_words')
        if not valid_interval(s): counts['invalid_segment']+=1;segment_issues.append('invalid_segment')
        if valid_interval(s) and s['end']>duration+.001:
            counts['segment_outside_clip']+=1;segment_issues.append('segment_outside_clip')
        items=[]
        for w in words:
            total+=len(normalized(w.get('word','')))
            issues=[]
            if not valid_interval(w): issues.append('invalid_interval')
            else:
                if w['end']>duration+.001: issues.append('outside_clip')
                if valid_interval(s) and (w['start']<s['start']-.001 or w['end']>s['end']+.001): issues.append('outside_segment')
                if previous is not None and w['start']<previous-.001: issues.append('order_or_overlap')
                previous=w['end']
            if w.get('timing_issue'): issues.append('native_timing_issue')
            if mismatch: issues.append('text_word_mismatch')
            if not issues: valid+=len(normalized(w.get('word','')))
            else:
                counts.update(issues);items.append({'word':w.get('word'),'start':w.get('start'),'end':w.get('end'),'issues':issues})
        if items or segment_issues:
            cases.append({'segment_id':s.get('id'),'start':s.get('start'),'end':s.get('end'),'text':s.get('text'),
                          'issues':segment_issues,'words':items})
    text_tokens=sum(len(normalized(s.get('text',''))) for s in segments)
    return {'total_words':total,'text_tokens':text_tokens,'valid_words':valid,'coverage':valid/text_tokens if text_tokens else None,
            'control_eligible':bool(segments and total and valid==text_tokens==total and not cases),
            'counts':dict(counts),'cases':cases,'transformations':[],
            'note':'Native timings retained. No gold-based repair, interpolation or uniform boundaries.'}


def prepare_turns(spec,audio,context):
    from backend.engine import infer_turns
    started=time.monotonic()
    turns=infer_turns(str(audio),[],__import__('os').environ.get('HF_TOKEN',''),
        diarization_model='community-1',diarization_device=spec['pipeline']['diarization_device'],
        lab_refinement={'parameters':spec['parameters'],'precision':'segments','export_acoustic_reference':True})
    turns.pop('lab_refinement',None)
    return {'status':'done','turns':turns,'performance':{'total_seconds':time.monotonic()-started,
            'refiner_seconds':0.,'peak_ram_bytes':0},'audio_sha256':spec['audio_sha256']}


def acoustic_observations(baseline,turns,audio,parameters):
    from backend.refinement import AcousticSpeakerResolver,RefinementConfig,labeled_turns,refine
    info=turns.get('acoustic_reference')
    if not info:
        return {'status':'unavailable','segments':baseline,'decisions':[],'seconds':0.,'error':'Shared acoustic centroids unavailable'}
    started=time.monotonic()
    from backend.engine import _load_diarization_waveform
    from pyannote.audio.pipelines.speaker_verification import PretrainedSpeakerEmbedding
    import torch
    torch.set_num_threads(int(__import__('os').environ.get('LOCAL_WHISPER_LAB_THREADS','2')))
    encoder=PretrainedSpeakerEmbedding(info['embedding'],device=torch.device(info['device']))
    audio_data=_load_diarization_waveform(str(audio))
    if encoder.sample_rate!=info['sample_rate'] or encoder.sample_rate!=audio_data['sample_rate']:
        raise RuntimeError('Shared embedding sample rate mismatch')
    config=RefinementConfig(**parameters)
    resolver=AcousticSpeakerResolver(encoder,info['centroids'],audio_data['waveform'],audio_data['sample_rate'],config)
    labeled,_=labeled_turns(turns)
    final,decisions=refine(baseline,labeled,resolver,config)
    return {'segments':final,'decisions':decisions,'status':'degraded' if any(d['reason']=='refiner_failed' for d in decisions) else 'done',
            'seconds':time.monotonic()-started}


def prepare_asr(spec,request,work,context):
    from backend.runner import run_file
    shared=read_snapshot(spec['shared_turns']['path'],spec['shared_turns']['key'])
    from backend.storage import digest_file
    if digest_file(request['audio_path'])!=shared['audio_sha256']: raise ValueError('Shared turns audio mismatch')
    if spec.get('asr_origin'):
        origin=read_snapshot(spec['asr_origin'],spec['asr_key'])
        raw=copy.deepcopy(origin['asr_segments']);metrics=copy.deepcopy(origin['pipeline_metrics'])
        original=origin.get('original_asr_seconds',0.)
        asr_peak=origin.get('original_asr_peak_ram_bytes',0)
    else:
        asr_request={k:v for k,v in request.items() if k!='lab_refinement'}
        asr_request.update(diarize=False,diarization_start='off')
        # Qwen Balanced keeps decoding fixed; word control needs explicit alignment.
        if request['transcription_backend']=='qwen3_asr': asr_request['diarization_precision']='words'
        result=run_file(asr_request,work,lambda *_:None,context)
        raw=copy.deepcopy(result['raw_segments']);metrics=result['metrics'];original=0.
        asr_peak=0
        for s in raw:
            s['speaker']=None
            for w in s.get('words',[]): w['speaker']=None
    turns=shared['turns']
    duration=context._audio_duration(request['audio_path'])
    diagnostic=timestamp_diagnostics(raw,duration)
    baseline=assign_speakers(raw,turns['standard'],turns.get('exclusive'),'segments')
    observation=None
    if request.get('lab_refinement'):
        observation=acoustic_observations(baseline,turns,request['audio_path'],spec['parameters'])
    metrics={**metrics,'diarization_seconds':shared['performance']['total_seconds'],'diarization_reused':True}
    return {'segments':baseline,'raw_segments':raw,'turns':turns,'diarization_ran':True,'lab_refinement':observation,
            'metrics':metrics,'original_asr_seconds':original,'original_diarization_seconds':shared['performance']['total_seconds'],
            'original_peak_ram_bytes':max(shared['performance']['peak_ram_bytes'],asr_peak),
            'timestamp_diagnostics':diagnostic}
