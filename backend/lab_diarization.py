"""Diarizer campaign: frozen ASR, native turn scoring and real application assignment."""
import copy
import csv
import io
import json
import os
import time
from pathlib import Path
from backend.storage import atomic_json,digest_file
from backend.quality import assign_speakers,valid_interval,word_text_spans
from backend.lab_metrics import normalized,evaluate
from backend.lab_suite import read_snapshot
from backend.diarization_resources import policy,preflight,ResourceError

NAME='diarization-comparison-en'
MODELS=('community-1','nemotron-3')


def configure(record,root):
    record.update(budget_seconds=1800,phase_budget_seconds=1200,phase_count=3,variants=['segments','words'],
        turn_results=[],assignment_results=[],asr_sources={},criteria={'der_gain':.01,'minimum_common_words':100},
        selection_note='Exploratory previously examined AMI; correlated channels; AMI training overlap possible',
        reference_note='Transcript turns include internal pauses; word intervals are separate sensitivity gold, not repaired transcript gold',
        split_audit={'status':'training_development_overlap','meetings':{'ES2002':'scenario train / full-corpus ASR train','ES2003':'scenario development / full-corpus ASR train'},
            'source':'https://groups.inf.ed.ac.uk/ami/corpus/datasets.shtml',
            'model_training_source':'https://huggingface.co/nvidia/Nemotron-3-Diarization',
            'reason':'Both meetings belong to AMI train/development partitions reported in Nemotron training. Not an independent unseen evaluation.'},
        runtime='official NeMo-Speech.cpp Q8_0 v3-offline; no Laya')
    record['resource_policy']={m:policy(m) for m in MODELS}
    # Recover only immutable ASR origins from completed campaign preparations.
    for p in sorted((Path(root)/'campaigns').glob('*/record.json'),key=lambda p:p.stat().st_mtime,reverse=True):
        old=json.loads(p.read_text())
        if old.get('name')!='asr-comparison-en' or old.get('status')!='done': continue
        for phase in old['phases']:
            if phase.get('asr_id') not in ('turbo','qwen') or phase['number']>3: continue
            run_path=Path(root)/'runs'/phase['run_id']/'record.json'
            if not run_path.exists(): continue
            run=json.loads(run_path.read_text())
            for prep in run.get('preparations',[]):
                key=prep.get('asr_key'); path=Path(root)/'asr-origins'/str(key)/'snapshot.json'
                slot=prep['dataset_id']+':'+phase['asr_id']
                if slot in record['asr_sources'] or not path.exists(): continue
                try:
                    source=read_snapshot(path,key)
                    if not source.get('asr_segments'): continue
                    if prep['dataset_id'] not in {d['id'] for d in record['datasets']}: continue
                    old_ds=next((d for d in run.get('datasets',[]) if d['id']==prep['dataset_id']),{})
                    current_ds=next(d for d in record['datasets'] if d['id']==prep['dataset_id'])
                    if old_ds.get('audio_sha256')!=current_ds['audio_sha256']:continue
                    record['asr_sources'][slot]={'path':str(path),'key':key,'sha256':digest_file(path),
                        'campaign_id':old['id'],'pipeline':run['pipeline'],'identity':run.get('asr_identity')}
                except (OSError,ValueError): continue


def readiness(root,record):
    from backend.lab_readiness import community_available
    from backend.nemotron_assets import availability
    from backend.nemotron import NATIVE_CPU_THREADS
    state=availability(True);errors=[]
    if not state['available']: errors.append(state['reason'])
    allowed=int(os.environ.get('LOCAL_WHISPER_NEMOTRON_CPU_THREADS','2'))
    if NATIVE_CPU_THREADS>allowed: errors.append('Runtime ufficiale richiede 4 thread CPU interni non configurabili; limite approvato 2. Inferenza bloccata.')
    community=community_available()
    if not community: errors.append('Pesi Community-1 locali incompleti')
    monitor=preflight()
    if not monitor['available']:errors.append('Monitor RSS/footprint non disponibile; nessuna inferenza')
    from backend.lab_dataset import load_dataset
    for d in record['datasets']:
        _,audio,_=load_dataset(Path(root),d['id'])
        if digest_file(audio)!=d['audio_sha256'] or digest_file(Path(root)/'datasets'/d['id']/'reference.json')!=d['reference_sha256']:errors.append('Audio/reference cambiati')
    skipped_origins={}
    for slot,origin in record['asr_sources'].items():
        try:
            read_snapshot(origin['path'],origin['key'])
            if digest_file(origin['path'])!=origin['sha256']: skipped_origins[slot]='Origine ASR cambiata'
        except (OSError,ValueError):skipped_origins[slot]='Origine ASR non verificabile'
    return {'ready':not errors,'errors':errors,'requirements':{'nemotron':state['available'],'community-1':community},
            'nemotron':state,'native_cpu_threads':NATIVE_CPU_THREADS,'cpu_threads_authorized':allowed,
            'asr_origins':len(record['asr_sources'])-len(skipped_origins),'skipped_origins':skipped_origins,
            'resource_policy':{m:policy(m) for m in MODELS},'memory_monitor':monitor,
            'models_loaded':False,'downloads':False}


def native_score(reference,turns,duration,collar=.25,word_gold=False,mapping=None):
    from backend.lab_metrics import annotation
    from pyannote.core import Timeline,Segment
    from pyannote.metrics.diarization import DiarizationErrorRate
    intervals=reference.get('turns')
    if word_gold:
        intervals=[]
        for w in reference.get('words',[]):
            if valid_interval(w) and w.get('speaker') not in (None,'UNKNOWN'):
                intervals.append((w['start'],w['end'],w['speaker']))
        # Union overlapping words per speaker, preserving every genuine silent gap.
        merged=[]
        for speaker in sorted({s for _,_,s in intervals}):
            group=[]
            for a,b,s in sorted(t for t in intervals if t[2]==speaker):
                if group and a<=group[-1][1]:group[-1][1]=max(group[-1][1],b)
                else:group.append([a,b,s])
            merged.extend(group)
        intervals=merged
    if not reference.get('verified') or not intervals:return None
    uem=Timeline([Segment(a,b) for a,b in reference.get('uem',[[0,duration]])])
    hypothesis=annotation(turns)
    metric=DiarizationErrorRate(collar=collar,skip_overlap=False)
    if mapping is not None:
        from pyannote.metrics.identification import IdentificationErrorRate
        hypothesis=hypothesis.rename_labels(mapping={s:mapping.get(s,'UNMAPPED:'+str(s)) for s in hypothesis.labels()})
        metric=IdentificationErrorRate(collar=collar,skip_overlap=False)
    detail=metric(annotation(intervals),hypothesis,uem=uem,detailed=True)
    den=detail['total'];errors=detail['confusion']+detail['missed detection']+detail['false alarm']
    return {'der':errors/den if den else None,'speaker_seconds':den,'error_seconds':errors,
            'confusion_seconds':detail['confusion'],'missed_seconds':detail['missed detection'],
            'false_alarm_seconds':detail['false alarm'],'collar':collar,'overlap_included':True,
            'gold_type':'native_word_intervals' if word_gold else 'transcript_turns'}


def timed_mask(source,duration):
    mask=copy.deepcopy(source)
    for s in mask:
        s['speaker']=None
        for w in s.get('words',[]):
            okay=valid_interval(w) and not w.get('timing_issue') and w['end']<=duration+.001 and (
                not valid_interval(s) or s['start']-.001<=w['start'] and w['end']<=s['end']+.001)
            w['speaker']='TIMED' if okay else None
    return mask


def assignment(reference,source,turns,duration,precision,mapping):
    from backend.lab_asr_campaign import lexical_labels
    assigned=assign_speakers(source,turns['standard'],turns.get('exclusive'),precision)
    if normalized(' '.join(s.get('text','') for s in source)) != normalized(' '.join(s.get('text','') for s in assigned)):
        raise ValueError('Assegnazione ha cambiato testo ASR: contratto lessicale violato')
    raw_words=[w for s in source for w in s.get('words',[])];words=[w for s in assigned for w in s.get('words',[])]
    if [(w.get('word'),w.get('start'),w.get('end')) for w in raw_words]!=[(w.get('word'),w.get('start'),w.get('end')) for w in words]:
        raise ValueError('Ordine/parole/timestamp nativi cambiati')
    # Score on unchanged original ASR boundaries/times, replacing labels only.
    scoring=copy.deepcopy(source);counter=0;counts={'direct_timed_words':0,'inherited_words':0,'segment_fallback_words':0}
    for s in scoring:
        native=s.get('words') or [];joined=''.join(w.get('word','') for w in native).strip();spaced=' '.join(w.get('word','').strip() for w in native).strip()
        aligned=word_text_spans(s.get('text',''),native)
        exact=s.get('text','').strip() in (joined,spaced)
        per_word=bool(precision in ('words','words_legacy') and native and (aligned['status']=='verified' if precision=='words' else exact) and any(valid_interval(w) and not w.get('timing_issue') for w in native))
        if not per_word:counts['segment_fallback_words']+=len(normalized(s.get('text','')))
        for wi,w in enumerate(native):
            w['speaker']=words[counter].get('speaker');counter+=1
            method='segment_fallback_words' if not per_word else 'direct_timed_words' if valid_interval(w) and not w.get('timing_issue') else 'inherited_words'
            if per_word:
                text=s.get('text','')[slice(*aligned['spans'][wi])] if precision=='words' and aligned['status']=='verified' else w.get('word','')
                counts[method]+=len(normalized(text))
        # Non-word fallback uses exact source segment attribution.
        s['speaker']=assign_speakers([s],turns['standard'],turns.get('exclusive'),'segments')[0].get('speaker')
    metrics=evaluate(reference,scoring,duration,turns['standard'],fixed_mapping=mapping)
    product=evaluate(reference,assigned,duration,fixed_mapping=mapping)
    for k in ('der','der_detail_seconds','speaker_confusion','missed_speech','false_alarm'):metrics[k]=product.get(k)
    detail={'segments':scoring,'baseline_speaker_mapping':mapping,'metrics':metrics}
    labels=lexical_labels(reference,detail) or {}
    mask_detail={**detail,'segments':timed_mask(source,duration),'baseline_speaker_mapping':{'TIMED':'TIMED'}}
    eligible={i for i,v in (lexical_labels(reference,mask_detail) or {}).items() if v['predicted']=='TIMED'}
    return {'segments':assigned,'scoring_segments':scoring,'metrics':metrics,'labels':labels,
            'alignment_diagnostics':[{'source_segment':i,**word_text_spans(s.get('text',''),s.get('words') or [])} for i,s in enumerate(source)],
            'timed_labels':{i:v for i,v in labels.items() if i in eligible},'assignment_counts':counts}


def common_speaker(rows,field='labels'):
    if not rows:return {'words':0,'scores':{}}
    labels=[{int(k):v for k,v in row[field].items()} for row in rows]
    common=set.intersection(*(set(l) for l in labels))
    return {'words':len(common),'scores':{r['case_key']:{'words':len(common),
            'errors':sum(l[i]['predicted']!=l[i]['expected'] for i in common)} for r,l in zip(rows,labels)}}


def worker(spec,audio):
    from backend.engine import infer_turns
    started=time.monotonic()
    import subprocess,tempfile
    with tempfile.TemporaryDirectory(prefix='diar-smoke-') as tmp:
        if spec.get('smoke_seconds'):
            destination=Path(tmp)/'smoke.wav'
            subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(audio),'-t',str(spec['smoke_seconds']),'-ac','1','-ar','16000',str(destination)],check=True)
            audio=destination
        turns=infer_turns(str(audio),[],os.environ.get('HF_TOKEN',''),diarization_model=spec['diarizer'],diarization_device=spec.get('device','auto'))
    return {'status':'done','turns':turns,'performance':{'total_seconds':time.monotonic()-started,'refiner_seconds':0.,
        'peak_ram_bytes':turns.get('peak_ram_bytes') or 0,'peak_footprint_bytes':turns.get('peak_footprint_bytes')}}


def comparison(root,record):
    from backend.lab_metrics import aggregate
    root=Path(root);native=[];assign=[];individual=[]
    # Preserve sealed outputs. Reporting uses maximum of independently sampled
    # parent/native worker-tree peaks, since short processes can evade one sampler.
    reporting_rows=copy.deepcopy(record['turn_results'])
    for row in reporting_rows:
        p=root/'campaigns'/record['id']/'turns'/row['case_key']/'result.json'
        if row['status']=='done' and p.exists():
            saved=json.loads(p.read_text()).get('turns',{})
            for key in ('peak_ram_bytes','peak_footprint_bytes'):
                values=[v for v in (row['performance'].get(key),saved.get(key)) if v is not None]
                row['performance'][key]=max(values) if values else None
    for split in ('calibration','evaluation'):
        for channel in ('all','Mix-Headset','Array1-01'):
            selected={d['id'] for d in record['datasets'] if d['split']==split and (channel=='all' or d['channel']==channel)}
            rows=[r for r in reporting_rows if r['status']=='done' and r['dataset_id'] in selected]
            ids=set.intersection(*({r['dataset_id'] for r in rows if r['diarizer']==m} for m in MODELS))
            for model in MODELS:
                rs=[r for r in rows if r['diarizer']==model and r['dataset_id'] in ids];values={}
                for key in ('transcript_025','transcript_0','words_025','words_0'):
                    ms=[r['native_metrics'][key] for r in rs if r['native_metrics'][key] is not None]
                    den=sum(m['speaker_seconds'] for m in ms);num=sum(m['error_seconds'] for m in ms)
                    values[key]={'der':num/den if den else None,'speaker_seconds':den,'error_seconds':num,
                        **{k:sum(m[k] for m in ms) for k in ('confusion_seconds','missed_seconds','false_alarm_seconds')}}
                native.append({'split':split,'channel':channel,'diarizer':model,'clips':len(rs),'paired_ids':sorted(ids),'metrics':values,
                    'count_correct':sum(r['speaker_count']['correct'] for r in rs),'count_mae':sum(r['speaker_count']['absolute_error'] for r in rs)/len(rs) if rs else None,
                    'seconds':sum(r['performance']['total_seconds'] for r in rs) if rs else None,
                    'peak_ram_bytes':max((r['performance']['peak_ram_bytes'] for r in rs),default=None),
                    'peak_footprint_bytes':max((r['performance'].get('peak_footprint_bytes') or 0 for r in rs),default=0) or None})
                own=[r for r in rows if r['diarizer']==model]
                if own:
                    own_ids={r['dataset_id'] for r in own};metrics={}
                    for key in ('transcript_025','transcript_0','words_025','words_0'):
                        ms=[r['native_metrics'][key] for r in own if r['native_metrics'][key] is not None]
                        den=sum(m['speaker_seconds'] for m in ms);num=sum(m['error_seconds'] for m in ms)
                        metrics[key]={'der':num/den if den else None,'speaker_seconds':den,'error_seconds':num,
                            **{k:sum(m[k] for m in ms) for k in ('confusion_seconds','missed_seconds','false_alarm_seconds')}}
                    own_assign=[]
                    for asr in ('turbo','qwen'):
                        for precision in ('segments','words'):
                            rs_asr=[r for r in record['assignment_results'] if r['status']=='done' and r['dataset_id'] in own_ids and r['diarizer']==model and r['asr_id']==asr and r['precision']==precision]
                            stats=aggregate([{**r,'performance':{**r['performance'],'peak_ram_bytes':0}} for r in rs_asr])
                            own_assign.append({**stats,'asr_id':asr,'precision':precision,
                                'assignment_counts':{k:sum(r['assignment_counts'][k] for r in rs_asr) for k in ('direct_timed_words','inherited_words','segment_fallback_words')}})
                    individual.append({'split':split,'channel':channel,'diarizer':model,'clips':len(own),'metrics':metrics,
                        'seconds':sum(r['performance']['total_seconds'] for r in own),
                        'count_correct':sum(r['speaker_count']['correct'] for r in own),
                        **{k:max((r['performance'].get(k) or 0 for r in own),default=0) or None for k in ('peak_ram_bytes','peak_footprint_bytes')},
                        'assignment':own_assign,'comparative':False})
            for asr in ('turbo','qwen'):
                ars=[r for r in record['assignment_results'] if r['dataset_id'] in ids and r['asr_id']==asr and r['status']=='done']
                configs=[(m,p) for m in MODELS for p in ('segments','words')]
                paired=set.intersection(*({r['dataset_id'] for r in ars if (r['diarizer'],r['precision'])==c} for c in configs))
                common={};timed={}
                for id in paired:
                    ds=[r for r in ars if r['dataset_id']==id]
                    common[id]=common_speaker(ds);timed[id]=common_speaker(ds,'timed_labels')
                for model,precision in configs:
                    rs=[r for r in ars if r['dataset_id'] in paired and r['diarizer']==model and r['precision']==precision]
                    scored=[{**r,'performance':{**r['performance'],'peak_ram_bytes':r['performance'].get('peak_ram_bytes') or 0}} for r in rs]
                    stats=aggregate(scored);stats['peak_ram_bytes']=None
                    stats.update(split=split,channel=channel,asr_id=asr,diarizer=model,precision=precision,
                        paired_ids=sorted(paired),common_words=0,common_errors=0,timed_common_words=0,timed_common_errors=0)
                    for r in rs:
                        for prefix,group in (('',common),('timed_',timed)):
                            v=group[r['dataset_id']]['scores'][r['case_key']]
                            stats[prefix+'common_words']+=v['words'];stats[prefix+'common_errors']+=v['errors']
                    for prefix in ('','timed_'):
                        stats[prefix+'common_wder']=stats[prefix+'common_errors']/stats[prefix+'common_words'] if stats[prefix+'common_words'] else None
                    stats['assignment_counts']={k:sum(r['assignment_counts'][k] for r in rs) for k in ('direct_timed_words','inherited_words','segment_fallback_words')}
                    stats['outcomes']={k:sum(r.get('outcomes',{}).get(k,0) for r in rs) for k in ('correct_corrections','new_errors','changed_words')}
                    assign.append(stats)
    assessments=[]
    native_eval={r['diarizer']:r for r in native if r['split']=='evaluation' and r['channel']=='all'}
    for asr in ('turbo','qwen'):
        group={r['diarizer']:r for r in assign if r['split']=='evaluation' and r['channel']=='all' and r['asr_id']==asr and r['precision']=='words'}
        base=native_eval['community-1'];candidate=native_eval['nemotron-3'];b=group['community-1'];c=group['nemotron-3'];reasons=[]
        gain=None
        if base['clips']!=6 or candidate['clips']!=6 or base['metrics']['transcript_025']['der'] is None:reasons.append('incomplete_paired_clips')
        else:
            gain=base['metrics']['transcript_025']['der']-candidate['metrics']['transcript_025']['der']
            secondary=base['metrics']['words_0']['der'];other=candidate['metrics']['words_0']['der']
            if secondary is None or other is None or gain*(secondary-other)<0:reasons.append('gold_disagreement_or_unavailable')
            if gain<.01:reasons.append('der_gain_below_one_point')
        if c['timed_common_words']<100 or not c['reference_words'] or c['timed_common_words']/c['reference_words']<.5:reasons.append('insufficient_word_coverage')
        if c['common_wder'] is None or b['common_wder'] is None or c['common_wder']>b['common_wder']:reasons.append('common_wder_no_gain_or_regression')
        assessments.append({'asr_id':asr,'promising':not reasons,'reasons':reasons,'der_gain':gain,
            'production_default_unchanged':True,'limitation':'Training/development AMI overlap; exploratory even if criteria pass'})
    return {'native':native,'assignment':assign,'individual':individual,'assessment':assessments,'claim':'Exploratory correlated AMI; no promotion',
            'paired_clips':len(set.intersection(*({r['dataset_id'] for r in record['turn_results'] if r['status']=='done' and r['diarizer']==m} for m in MODELS)))}


def execute(root,id,context):
    from backend import lab,lab_campaign as campaign
    from backend.lab_dataset import load_dataset
    from backend.refinement import labeled_turns
    root=Path(root);job_id='campaign-'+id
    job={'id':job_id,'segments':[],'status':'queued','cancel_requested':False};context.jobs[job_id]=job
    @context.heavy_job
    def run(_):
        record=campaign.read(root,id);record.pop('diarization_comparison',None)
        if record['status']!='queued':return
        start=time.monotonic();deadline=start+record['budget_seconds']
        record.update(status='running',started_at=campaign.now())
        def save():
            record['cancel_requested']=record.get('cancel_requested') or campaign.read(root,id).get('cancel_requested',False)
            campaign.save(root,record)
        def check(stop=deadline):
            if campaign.read(root,id).get('cancel_requested'):job['cancel_requested']=True
            if job['cancel_requested']:raise RuntimeError('Campaign canceled')
            if time.monotonic()>=min(stop,deadline):raise TimeoutError('Budget campagna diarizzazione raggiunto')
        def infer(d,model,folder,stop,smoke=False):
            check(stop);folder.mkdir(parents=True,exist_ok=True)
            return lab.supervise({'operation':'diarizer_turns','root':str(root),'dataset_id':d['id'],
                'diarizer':model,'device':record.get('devices',{}).get(model,'auto'),
                'smoke_seconds':10 if smoke else None,
                'resources':policy(model),'deadline':stop},folder,context,job)
        try:
            ready=readiness(root,record)
            if not ready['ready']:raise RuntimeError('; '.join(ready['errors']))
            record['skipped_asr_origins']=ready.get('skipped_origins',{})
            record['resource_policy']={m:policy(m) for m in MODELS}
            record['blocked_models']={}
            save();campaign.update_progress(root,id,phase=1,activity='Smoke Nemotron · calibrazione',cases_completed=0,cases_total=None,worker_status='idle')
            smoke=infer(record['datasets'][0],'nemotron-3',campaign.path(root,id)/'smoke',min(deadline,time.monotonic()+180),True)
            record['smoke']={'performance':smoke['performance'],'device':smoke['turns']['device']}
            record['devices']={'nemotron-3':smoke['turns']['device']};save()
            stop=min(deadline,time.monotonic()+1200)
            campaign.update_progress(root,id,phase=2,activity='Diarizzazione senza ASR',cases_completed=0,cases_total=24,paired_clips=0,clips_total=12)
            try:
                for d in record['datasets']:
                    for model in MODELS:
                        check(stop);key=d['id']+'-'+model;folder=campaign.path(root,id)/'turns'/key
                        if model in record['blocked_models']:
                            record['turn_results'].append({'status':'skipped','dataset_id':d['id'],'diarizer':model,'case_key':key,
                                'reason':record['blocked_models'][model]['reason']});save();continue
                        campaign.update_progress(root,id,clip=d['id'],variant=model)
                        try:
                            result=infer(d,model,folder,stop);gold=load_dataset(root,d['id'])[2];t=result['turns']['standard']
                            metrics={k:native_score(gold,t,d['duration'],collar,word) for k,collar,word in (
                                ('transcript_025',.25,False),('transcript_0',0.,False),('words_025',.25,True),('words_0',0.,True))}
                            regions=gold.get('uem',[[0,d['duration']]])
                            expected=len({s for a,b,s in gold['turns'] if any(a<y and b>x for x,y in regions)})
                            predicted=len({s for a,b,s in t if any(a<y and b>x for x,y in regions)})
                            row={'status':'done','dataset_id':d['id'],'diarizer':model,'case_key':key,'performance':result['performance'],
                                'native_metrics':metrics,'speaker_count':{'expected':expected,'predicted':predicted,'correct':expected==predicted,'absolute_error':abs(expected-predicted)},
                                'turns_sha256':digest_file(folder/'result.json'),'device':result['turns']['device']}
                        except RuntimeError as exc:
                            if job.get('cancel_requested'):raise
                            row={'status':'error','dataset_id':d['id'],'diarizer':model,'case_key':key,'error':str(exc)}
                            if isinstance(exc,ResourceError):
                                row.update(reason=exc.reason,performance=exc.details)
                                record['blocked_models'][model]={'reason':exc.reason,**exc.details}
                        record['turn_results'].append(row);save()
                        campaign.update_progress(root,id,cases_completed=len(record['turn_results']),paired_clips=comparison(root,record)['paired_clips'])
            except TimeoutError:
                check()  # A phase deadline still leaves global budget for completed-case replay.
                record['diarization_phase_partial']=True;save()
            campaign.update_progress(root,id,phase=3,activity='Replay testo congelato / scoring',cases_completed=0,cases_total=96,worker_status='scoring')
            for d in record['datasets']:
                for model in MODELS:
                    tr=next((r for r in record['turn_results'] if r['dataset_id']==d['id'] and r['diarizer']==model and r['status']=='done'),None)
                    if not tr:continue
                    turns=json.loads((campaign.path(root,id)/'turns'/tr['case_key']/'result.json').read_text())['turns']
                    gold=load_dataset(root,d['id'])[2];labeled,_=labeled_turns(turns)
                    mapping=evaluate(gold,[{'start':a,'end':b,'speaker':s,'text':''} for a,b,s in labeled['standard']],d['duration'])['speaker_mapping']
                    for asr in ('turbo','qwen'):
                        slot=d['id']+':'+asr;origin=record['asr_sources'].get(slot)
                        if not origin or slot in record['skipped_asr_origins']:continue
                        check()
                        try:
                            if digest_file(origin['path'])!=origin['sha256']:raise ValueError('Origine ASR mutata')
                            source=read_snapshot(origin['path'],origin['key'])['asr_segments']
                        except (OSError,ValueError) as exc:
                            record['skipped_asr_origins'][slot]=str(exc);save();continue
                        baseline=None
                        for precision in ('segments','words'):
                            check();started=time.monotonic();key=d['id']+'-'+model+'-'+asr+'-'+precision
                            value=assignment(gold,source,turns,d['duration'],precision,mapping)
                            if baseline is None:baseline=value
                            ids=set(value['labels']) & set(baseline['labels']);outcomes={'correct_corrections':0,'new_errors':0,'changed_words':0}
                            for i in ids:
                                before=baseline['labels'][i];after=value['labels'][i]
                                if before['predicted']!=after['predicted']:
                                    outcomes['changed_words']+=1
                                    outcomes['correct_corrections']+=before['predicted']!=before['expected'] and after['predicted']==after['expected']
                                    outcomes['new_errors']+=before['predicted']==before['expected'] and after['predicted']!=after['expected']
                            detail={**value,'source':source,'turns':turns,'reference':gold,'mapping':mapping,'asr_origin':origin,'outcomes':outcomes}
                            folder=campaign.path(root,id)/'cases';folder.mkdir(exist_ok=True)
                            atomic_json(folder/(key+'.json'),detail)
                            row={k:v for k,v in value.items() if k not in ('segments','scoring_segments')}
                            row.update(case_key=key,dataset_id=d['id'],diarizer=model,asr_id=asr,precision=precision,status='done',outcomes=outcomes,
                                performance={'total_seconds':time.monotonic()-started,'refiner_seconds':0.,'peak_ram_bytes':None})
                            record['assignment_results'].append(row);save()
                            campaign.update_progress(root,id,clip=d['id'],variant=model+' / '+asr+' / '+precision,cases_completed=len(record['assignment_results']))
            from backend.lab_advisor import consult
            check();campaign.update_progress(root,id,activity='Audit metodologico Gemini',worker_status='advisor')
            advisor=consult(campaign.path(root,id)/'advisor','final',
                'Audit generale confronto diarizzatori su pochi meeting AMI già esaminati e canali correlati: DER separato da assegnazione, gold parola/turni distinto, fallback e copertura visibili, ASR congelato, nessun tuning. Quali limiti esplicitare? Nessun codice o dato privato fornito.',
                timeout=min(75,max(1,deadline-time.monotonic())),model='Gemini 3.8 Flash (High)')
            record['advisor'].append({k:advisor.get(k) for k in ('status','checkpoint','model','effective_model','seconds')})
            check();record['status']='done' if len(record['turn_results'])==24 and all(r['status']=='done' for r in record['turn_results']) else 'partial'
        except BaseException as exc:
            record.update(status='canceled' if job.get('cancel_requested') else 'partial' if isinstance(exc,TimeoutError) else 'error',error=str(exc)[:1000])
            if isinstance(exc,ResourceError):
                record.update(status='partial',resource_error={'reason':exc.reason,**exc.details},
                    memory_compatible=False if exc.reason=='memory_limit_exceeded' else None)
        finally:
            if 'memory_compatible' not in record:
                record['memory_compatible']=False if any(v.get('reason')=='memory_limit_exceeded' for v in record.get('blocked_models',{}).values()) else True if record['status']=='done' else None
            record.update(elapsed_seconds=time.monotonic()-start,finished_at=campaign.now());save()
            campaign.update_progress(root,id,activity='Campagna '+record['status'],worker_status='idle',paired_clips=comparison(root,record)['paired_clips'])
    try:run(job_id)
    finally:context.jobs.pop(job_id,None)


def case(root,id,key):
    from backend.lab_campaign import path
    if not isinstance(key,str) or not key or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in key):raise ValueError('Invalid case key')
    result=json.loads((path(root,id)/'cases'/(key+'.json')).read_text())
    dataset_id=key[:32]
    result['dataset_id']=dataset_id
    result['comparison_turns']={}
    if result.get('frozen_turns_origin'):
        result['comparison_turns']['nemotron-3']=result['turns']['standard']
        result['comparison_scope']='phase 1 saved native turns; not phase 2 fresh turns'
        return result
    for model in MODELS:
        source=path(root,id)/'turns'/(dataset_id+'-'+model)/'result.json'
        if source.exists():result['comparison_turns'][model]=json.loads(source.read_text())['turns']['standard']
    return result


def export(root,record,format):
    from backend.lab_campaign import path
    native_details={r['case_key']:json.loads((path(root,record['id'])/'turns'/r['case_key']/'result.json').read_text())
        for r in record['turn_results'] if r['status']=='done'}
    if format=='json':
        return json.dumps({**record,'details':{r['case_key']:case(root,record['id'],r['case_key']) for r in record['assignment_results']},
            'native_details':native_details,
            'advisor_details':[json.loads(p.read_text()) for p in (path(root,record['id'])/'advisor').glob('*.json')]},ensure_ascii=False,indent=2)
    if format!='csv':raise ValueError('Format json/csv')
    buffer=io.StringIO();writer=csv.DictWriter(buffer,fieldnames=['dataset_id','diarizer','asr_id','precision','status','reason','error','metrics','native_metrics','assignment_counts','outcomes','performance','provenance'])
    writer.writeheader()
    for row in record['turn_results']+record['assignment_results']:
        writer.writerow({k:json.dumps(row.get(k),ensure_ascii=False) if isinstance(row.get(k),(dict,list)) else row.get(k) for k in writer.fieldnames if k!='provenance'} |
            {'provenance':json.dumps({'campaign_id':record['id'],'dataset':next(d for d in record['datasets'] if d['id']==row['dataset_id']),
                'runtime':record['runtime'],'native':native_details.get(row['dataset_id']+'-'+row['diarizer']),
                'asr_source':record['asr_sources'].get(row['dataset_id']+':'+str(row.get('asr_id')))},ensure_ascii=False)})
    return buffer.getvalue()
