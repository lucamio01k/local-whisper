"""Exploratory paired ASR campaign; no downloads or inference on preparation."""
import copy
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from backend.storage import digest_file
from backend.lab_storage import atomic_json

NAME='asr-comparison-en'
CONFIGS=[{'id':'turbo','model':'large-v3-turbo','transcription_backend':'whisper_cpp'},
         {'id':'v3','model':'large-v3','transcription_backend':'whisper_cpp'},
         {'id':'qwen','model':'qwen3-asr-1.7b','transcription_backend':'qwen3_asr'}]
PROMPTS={
 'protocol':'Checklist metodologica generale: confronto ASR su stessi audio e turni diarizzazione congelati; WER microaggregato, WDER ordinario con denominatori esposti e confronto sulla intersezione di parole gold comuni. Nessun dato privato fornito.',
 'calibration':'Checklist generale per adattatore ASR con chunk, offset e timestamp parola: isolamento gold, cache distinta per modello e aligner, misure di costo separate, congelamento scelta su calibrazione, nessuna uniformazione artificiale. Nessun dato privato fornito.',
 'final':'Checklist generale audit comparativo ASR e refiner speaker: test gia esplorato, pochi meeting, canali correlati, subset lessicale comune con copertura, tempi originali e replay distinti, nessuna promozione automatica. Nessun dato privato fornito.'}


def configure(record,root):
    record.update(asr_configurations=copy.deepcopy(CONFIGS),asr_availability={},shared_turns={},fixed_attribution_mappings={},
                  future_asr=[],selection_note='Exploratory: evaluation meeting already examined; microphones correlated; no automatic promotion',
                  schema_version=2)
    for kind in ('protocol','calibration'):
        source=Path(root).parent/'docs/lab/advisors/asr-comparison'/(kind+'.json')
        if source.exists():
            a=json.loads(source.read_text());a['budget_included']=False
            a['recommendations']=[{'decision':'accepted','items':['paired comparisons','explicit coverage','exploratory test status','fixed calibration choice']},
                                  {'decision':'discarded','items':['changing WDER definition','standardizing native timestamps','significance claims on one meeting'],
                                   'reason':'Preserve frozen protocol and genuine timing; insufficient independent sample'}]
            atomic_json(Path(root)/'campaigns'/record['id']/'advisor'/(kind+'.json'),a)
            record['advisor'].append({k:a.get(k) for k in ('checkpoint','status','model','effective_model','seconds','budget_included')})


def qwen_assets(context):
    """Check all indexed shards and runtime metadata, without importing model code."""
    runtime=context.BASE_DIR/'.venv-qwen/bin/python'
    folders=[context._qwen_snapshot(repo) for repo in context.QWEN_REPOS]
    if not runtime.is_file() or not all(folders): return {'available':False,'reason':'Qwen runtime/model/aligner incomplete offline'}
    files={}
    for repo,folder in zip(context.QWEN_REPOS,folders):
        folder=Path(folder)
        required={'config.json','preprocessor_config.json','tokenizer_config.json','vocab.json','merges.txt'}
        weights=list(folder.glob('*.safetensors'))
        for index in folder.glob('*.safetensors.index.json'):
            required.update(json.loads(index.read_text()).get('weight_map',{}).values());required.add(index.name)
        required.update(p.name for p in weights)
        if not weights or any(not (folder/name).is_file() or not (folder/name).stat().st_size for name in required):
            return {'available':False,'reason':'Qwen indexed model shards incomplete offline'}
        for name in sorted(required): files[repo+'/'+name]=digest_file(folder/name)
    try:
        result=subprocess.run([str(runtime),'-c',"import importlib.metadata as m,json; print(json.dumps({n:m.version(n) for n in ('mlx','mlx-audio','transformers')}))"],
                              capture_output=True,text=True,timeout=15,check=True)
        packages=json.loads(result.stdout)
    except (OSError,ValueError,subprocess.SubprocessError): return {'available':False,'reason':'Qwen runtime dependencies unavailable'}
    return {'available':True,'files':files,'packages':packages,'chunk_seconds':30,'max_chunk_tokens':1024,
            'alignment':'qwen_forced','word_timestamps':True}


def asr_assets(context):
    result={}
    for c in CONFIGS[:2]:
        model=context._whisper_cpp_model_path(c['model']);binary=context._whisper_cpp_binary()
        okay=bool(model and Path(model).is_file() and binary and os.access(binary,os.X_OK))
        result[c['id']]={'available':okay,'reason':None if okay else 'Whisper weights/binary absent offline'}
        if okay: result[c['id']].update(model_sha256=digest_file(model),binary_sha256=digest_file(binary),word_timestamps='native_token')
    result['qwen']=qwen_assets(context)
    return result


def lexical_labels(reference,detail,control=False):
    """Gold token index -> predicted label. Same UEM and normalization as metrics."""
    from backend.lab_metrics import normalized,correct_pairs,lexical_hypothesis
    from backend.quality import valid_interval
    if not reference.get('verified') or not reference.get('words'): return None
    if control and detail.get('word_control',{}).get('status')!='done': return None
    mapping=detail.get('baseline_speaker_mapping')
    if mapping is None: return None
    regions=reference.get('uem',[[0,detail['metrics']['audio_seconds']]])
    gold=[(t,w.get('speaker')) for w in reference['words'] for t in normalized(w['word'])]
    if [t for t,_ in gold]!=normalized(reference.get('text','')): return None
    valid_gold=set();index=0
    for w in reference['words']:
        tokens=normalized(w['word'])
        if valid_interval(w) and w.get('speaker') not in (None,'UNKNOWN') and any(a <= (w['start']+w['end'])/2 < b for a,b in regions):
            valid_gold.update(range(index,index+len(tokens)))
        index+=len(tokens)
    source=detail['word_control']['segments'] if control else detail['segments']
    hypothesis=lexical_hypothesis(source,regions,detail['metrics']['audio_seconds'])
    if hypothesis is None: return None
    # Filter gold lexical sequence before alignment, retaining original token IDs.
    gold_ids=sorted(valid_gold)
    pairs=correct_pairs([gold[i][0] for i in gold_ids],[t for t,_ in hypothesis])
    return {gold_ids[i]:{'expected':gold[gold_ids[i]][1],'predicted':mapping.get(hypothesis[j][1])} for i,j in pairs}


def comparison(root,record):
    from backend import lab
    from backend.lab_metrics import aggregate
    from backend.lab_dataset import load_dataset
    config_ids=[c['id'] for c in record['asr_configurations'] if record.get('asr_availability',{}).get(c['id'],{}).get('available',True)
                and c['id'] not in record.get('excluded_configurations',{})]
    runs={}
    for phase in record.get('phases',[]):
        if phase['number']>3: continue
        file=Path(root)/'runs'/phase['run_id']/'record.json'
        if file.exists(): runs[(phase['split'],phase['asr_id'])]=json.loads(file.read_text())
    output={}
    for split in ('calibration','evaluation'):
        selected=[d for d in record['datasets'] if d['split']==split]
        rows={c:[r for r in runs.get((split,c),{}).get('results',[]) if r['variant']=='baseline' and r['status']=='done'] for c in config_ids}
        paired=set.intersection(*({r['dataset_id'] for r in rows[c]} for c in config_ids)) if config_ids else set()
        summary=[];common_inputs={};reference_words=0
        for d in selected:
            if d['id'] not in paired: continue
            _,_,gold=load_dataset(Path(root),d['id']);reference_words+=len(__import__('backend.lab_metrics',fromlist=['normalized']).normalized(gold['text']))
            common_inputs[d['id']]={}
            for c in config_ids:
                row=next(r for r in rows[c] if r['dataset_id']==d['id'])
                file=Path(root)/'runs'/runs[(split,c)]['id']/row['case_key']/'result.json'
                if not file.exists(): continue
                detail=json.loads(file.read_text())
                common_inputs[d['id']][c]=lexical_labels(gold,detail)
                common_inputs[d['id']][c+':word_control']=lexical_labels(gold,detail,True)
        common=common_score(common_inputs,config_ids,reference_words)
        for c in config_ids:
            completed=[r for r in rows[c] if r['dataset_id'] in paired]
            for channel in ('all','Mix-Headset','Array1-01'):
                channel_ids={d['id'] for d in selected if channel=='all' or d['channel']==channel}
                rs=[r for r in completed if r['dataset_id'] in channel_ids]
                stats=aggregate(rs)
                diagnostic=[r.get('timestamp_diagnostics') or {} for r in rs]
                tokens=sum(t.get('text_tokens',0) for t in diagnostic);valid=sum(t.get('valid_words',0) for t in diagnostic)
                stats.update(asr_id=c,channel=channel,valid_timestamp_words=valid,timestamp_tokens=tokens,timestamp_coverage=valid/tokens if tokens else None,
                             word_control_clips=sum((r.get('word_control') or {}).get('status')=='done' for r in rs),
                             rtf=stats['total_seconds']/sum(d['duration'] for d in selected if d['id'] in {r['dataset_id'] for r in rs}) if rs else None)
                controls=[{'metrics':r['word_control']['metrics'],'performance':r['performance']} for r in rs if (r.get('word_control') or {}).get('status')=='done']
                stats['word_control']=aggregate(controls) if controls else None
                stats['word_control_baseline']=aggregate([r for r in rs if (r.get('word_control') or {}).get('status')=='done']) if controls else None
                stats['common']=common_score({k:v for k,v in common_inputs.items() if k in channel_ids},config_ids,
                    sum(len(__import__('backend.lab_metrics',fromlist=['normalized']).normalized(load_dataset(Path(root),d['id'])[2]['text'])) for d in selected if d['id'] in paired and d['id'] in channel_ids))
                summary.append(stats)
        case_rows=[{**r,'asr_id':c,'run_id':runs[(split,c)]['id']} for c in config_ids for r in rows[c] if r['dataset_id'] in paired]
        output[split]={'paired_ids':sorted(paired),'configurations':config_ids,'aggregates':summary,'common':common,'rows':case_rows,
                       'claim':'Exploratory; evaluation previously examined. Common lexical subset is conditional, not total accuracy.'}
    return output


def common_score(inputs,config_ids,reference_words):
    scores={c:{'errors':0,'words':0} for c in config_ids};controls={c:{'errors':0,'words':0} for c in config_ids}
    control_baseline={c:{'errors':0,'words':0} for c in config_ids}
    count=control_count=0
    for values in inputs.values():
        if any(values.get(c) is None for c in config_ids): continue
        ids=set.intersection(*(set(values[c]) for c in config_ids)) if config_ids else set()
        count+=len(ids)
        for c in config_ids:
            scores[c]['words']+=len(ids);scores[c]['errors']+=sum(values[c][i]['expected']!=values[c][i]['predicted'] for i in ids)
        if any(values.get(c+':word_control') is None for c in config_ids): continue
        word_ids=ids.intersection(*(set(values[c+':word_control']) for c in config_ids))
        control_count+=len(word_ids)
        for c in config_ids:
            controls[c]['words']+=len(word_ids);controls[c]['errors']+=sum(values[c+':word_control'][i]['expected']!=values[c+':word_control'][i]['predicted'] for i in word_ids)
            control_baseline[c]['words']+=len(word_ids);control_baseline[c]['errors']+=sum(values[c][i]['expected']!=values[c][i]['predicted'] for i in word_ids)
    for group in (scores,controls,control_baseline):
        for item in group.values(): item['wder']=item['errors']/item['words'] if item['words'] else None
    return {'words':count,'reference_words':reference_words,'coverage':count/reference_words if reference_words else None,'scores':scores,
            'word_control_words':control_count,'word_control_scores':controls,'word_control_baseline_scores':control_baseline}


def choose_candidate(root,record):
    result=comparison(root,record)['calibration']
    if len(result['paired_ids'])!=6: return {'asr_id':None,'reason':'Incomplete paired calibration; no candidate selected'}
    items=[s for s in result['aggregates'] if s['channel']=='all' and s['wer'] is not None and s['clips']==6 and s['coverage']['wer']==6]
    items.sort(key=lambda s:(s['wer'],-(s['timestamp_coverage'] or 0),s['total_seconds'],s['asr_id']))
    return {'asr_id':items[0]['asr_id'] if items else None,'reason':'Lowest calibration WER; ties: valid timing coverage, then cost',
            'calibration':[{k:s[k] for k in ('asr_id','wer','timestamp_coverage','total_seconds')} for s in items],
            'parameters':{},'finalist':None,'sweeps':[],'production_default_unchanged':True}


def execute(root,id,context):
    from backend import lab,lab_campaign as campaign
    from backend.lab_suite import seal_snapshot,read_snapshot
    from backend.lab_advisor import consult
    from backend.lab_dataset import load_dataset
    from backend.lab_metrics import evaluate
    from backend.refinement import labeled_turns
    root=Path(root);job_id='campaign-'+id
    job={'id':job_id,'segments':[],'status':'queued','cancel_requested':False};context.jobs[job_id]=job
    @context.heavy_job
    def work(_):
        r=campaign.read(root,id)
        if r['status']!='queued': return
        started=time.monotonic();deadline=started+r['budget_seconds']
        r.update(status='running',started_at=campaign.now());campaign.save(root,r)
        def persist():
            from backend.lab_sources import exclusive
            with exclusive(root,'campaign-start-'+id):
                r['cancel_requested']=r.get('cancel_requested') or campaign.read(root,id).get('cancel_requested',False)
                r.pop('asr_comparison',None);campaign.save(root,r)
        def checkpoint(stop=None):
            if campaign.read(root,id).get('cancel_requested'): job['cancel_requested']=True
            if job.get('cancel_requested'): raise RuntimeError('Campaign canceled')
            if time.monotonic()>=min(deadline,stop or deadline): raise TimeoutError('Campaign budget reached')
        def advice(kind,stop):
            checkpoint();remaining=min(deadline,stop)-time.monotonic()
            if kind!='final' and any(a.get('checkpoint')==kind for a in r['advisor']): return
            if remaining<=0: return
            campaign.update_progress(root,id,activity='Consulenza Gemini '+kind,worker_status='advisor',run_id=None)
            a=consult(campaign.path(root,id)/'advisor',kind,PROMPTS[kind],timeout=min(120,remaining))
            a['recommendations']=[{'decision':'accept','reason':'Paired samples, explicit lexical coverage, native timing and frozen selection'},
                                  {'decision':'reject','reason':'No change to ordinary WDER denominator, invented timing, new tuning or significance claims'}]
            atomic_json(campaign.path(root,id)/'advisor'/(kind+'.json'),a)
            r['advisor'].append({k:a.get(k) for k in ('checkpoint','status','model','effective_model','seconds')});persist();checkpoint()
        def shared(d,stop):
            checkpoint(stop)
            if d['id'] in r['shared_turns']: return
            folder=campaign.path(root,id)/'shared-turns'/d['id'];folder.mkdir(parents=True,exist_ok=True)
            key=hashlib.sha256(json.dumps({'campaign':id,'audio':d['audio_sha256'],'diarizer':'community-1'},sort_keys=True).encode()).hexdigest()
            campaign.update_progress(root,id,activity='Community-1 condivisa',clip=d['id'],variant=None,run_id=None)
            turns=lab.supervise({'operation':'shared_turns','root':str(root),'dataset_id':d['id'],'pipeline':r['pipeline'],
                   'parameters':{},'variant':'baseline','resources':{'threads':2,'rss_gib':8},'deadline':stop,'audio_sha256':d['audio_sha256']},folder,context,job)
            destination=seal_snapshot(folder,turns,key)
            r['shared_turns'][d['id']]={'path':str(destination),'key':key,'sha256':digest_file(destination)}
            # Gold used only to score/map already frozen model output, never infer turns.
            _,_,gold=load_dataset(root,d['id']);labeled,_=labeled_turns(turns['turns'])
            segments=[{'start':a,'end':b,'speaker':s,'text':''} for a,b,s in labeled['standard']]
            r['fixed_attribution_mappings'][d['id']]=evaluate(gold,segments,d['duration'])['speaker_mapping'];persist()
        def run(number,split,c,stop,variants=None):
            checkpoint(stop)
            datasets=[d for d in r['datasets'] if d['split']==split and d['id'] in r['shared_turns']]
            body={'dataset_ids':[d['id'] for d in datasets],'selection':'complete','variants':variants or ['baseline'],
                  'pipeline':{**r['pipeline'],**{k:v for k,v in c.items() if k!='id'}},'resource_profile':'light','mode':'frozen',
                  'budget_seconds':max(1,stop-time.monotonic()),'parameters':{},'notes':'Exploratory ASR comparison; shared Community-1'}
            rec=lab.prepare_run(body,context)
            rec.update(campaign_id=id,campaign_phase=number,asr_id=c['id'],asr_identity=r['asr_availability'][c['id']],
                       shared_turns=r['shared_turns'],fixed_attribution_mappings=r['fixed_attribution_mappings'],prepare_acoustic=bool(variants))
            atomic_json(lab.path_for(rec['id'])/'record.json',rec)
            phase={'number':number,'run_id':rec['id'],'kind':c['id'],'asr_id':c['id'],'split':split,'status':'running','started_at':campaign.now()}
            r['phases'].append(phase);persist()
            campaign.update_progress(root,id,phase=number,run_id=rec['id'],activity='Confronto '+c['id'],cases_completed=0,
                cases_total=len(datasets)*len(rec['variants']),paired_clips=0,clips_total=len(datasets),worker_status='idle')
            lab.execute_run(rec['id'],context,external_job=job,external_deadline=stop)
            result=lab.read_record(rec['id']);phase.update(status=result['status'],error=result.get('error'),paired_ids=campaign.paired(result['results'],rec['variants'])[1],elapsed=result.get('budget_elapsed_seconds'))
            if variants: phase['assessment']=[campaign.assessment(result['results'],v,r['criteria']) for v in ('laya_temporal','acoustic_laya')]
            persist();checkpoint();return result
        try:
            r['asr_availability']=asr_assets(context);persist()
            configs=[c for c in r['asr_configurations'] if r['asr_availability'][c['id']]['available']]
            for number in (1,2,3,4):
                stop=min(deadline,time.monotonic()+r['phase_budget_seconds'])
                campaign.update_progress(root,id,phase=number,run_id=None,worker_status='idle',clip=None,variant=None,
                    cases_completed=0,cases_total=None,paired_clips=0,clips_total=6)
                try:
                    if number==1:
                        advice('protocol',stop)
                        for d in r['datasets']:
                            if d['split']=='calibration': shared(d,stop)
                        for c in configs:
                            if c['id']!='qwen': run(1,'calibration',c,stop)
                    elif number==2:
                        for c in configs:
                            if c['id']=='qwen': run(2,'calibration',c,stop)
                        for c in configs:
                            phase=next((p for p in r['phases'] if p['number'] in (1,2) and p['asr_id']==c['id']),None)
                            if not phase or phase['status']!='done' or len(phase.get('paired_ids',[]))!=6:
                                r.setdefault('excluded_configurations',{})[c['id']]='Calibration incomplete; excluded from paired model selection'
                        r['locked']=choose_candidate(root,r);persist()
                        advice('calibration',stop)
                    elif number==3:
                        if not r.get('locked'): r['locked']=choose_candidate(root,r);persist()
                        for d in r['datasets']:
                            if d['split']=='evaluation': shared(d,stop)
                        for c in configs:
                            if c['id'] not in r.get('excluded_configurations',{}): run(3,'evaluation',c,stop)
                    else:
                        winner=(r.get('locked') or {}).get('asr_id')
                        phases=[p for p in r['phases'] if p['number']==3 and p['asr_id']==winner]
                        source=lab.read_record(phases[0]['run_id']) if phases else None
                        eligible=bool(source and len(source['results'])==6 and all(row['status']=='done' and (row.get('word_control') or {}).get('status')=='done' for row in source['results']))
                        r['asr_audit']={'status':'eligible' if eligible else 'unavailable','reason':None if eligible else 'All six evaluation clips need genuine consistent word control; no Laya benefit claim',
                            'candidate':winner,'no_tuning':True,'production_default_unchanged':True};persist()
                        if eligible: run(4,'evaluation',next(c for c in configs if c['id']==winner),stop,campaign.VARIANTS)
                        advice('final',stop)
                except TimeoutError as exc:
                    r.setdefault('phase_timeouts',[]).append({'phase':number,'reason':str(exc)});persist();checkpoint()
            r['status']='done' if all(p['status']=='done' for p in r['phases']) and not r.get('phase_timeouts') else 'partial'
        except BaseException as exc:
            r.update(status='canceled' if job.get('cancel_requested') else 'partial' if isinstance(exc,TimeoutError) else 'error',error=str(exc)[:1000])
        finally:
            r.update(finished_at=campaign.now(),elapsed_seconds=time.monotonic()-started);persist()
            campaign.update_progress(root,id,worker_status='idle',activity='Campagna '+r['status'])
    try: work(job_id)
    finally:
        context.jobs.pop(job_id,None)
        r=campaign.read(root,id)
        if r['status']=='queued' and job.get('stage')=='canceled':
            r['status']='canceled';campaign.save(root,r)
