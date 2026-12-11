"""Explicitly prepared, explicitly started decision-model campaign. No inference on import."""
import copy
import csv
import io
import json
import os
import time
import uuid
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from backend.storage import digest_file
from backend.lab_storage import atomic_json
from backend.lab_dataset import load_dataset

NAME='decision-model-en'
VARIANTS=['baseline','acoustic','laya_temporal','acoustic_laya']
INTERVALS={'calibration':('ES2002',[[60.,115.5],[226.5,282.],[282.,337.5]]),
           'evaluation':('ES2003',[[60.,115.5],[226.5,282.],[393.,448.5]])}
PIPELINE={'model':'large-v3-turbo','transcription_backend':'whisper_cpp','performance_profile':'balanced',
          'language':'en','glossary':'','expected_speakers':None,'diarization_model':'community-1',
          'diarization_precision':'segments','diarization_device':'auto'}
CRITERIA={'wder_gain':.01,'precision':.9,'minimum_changed_words':20,'new_error_rate':.01,'maximum_der_increase':.01}


def now(): return datetime.now(timezone.utc).isoformat()


def path(root,id):
    if not isinstance(id,str) or len(id)!=32 or any(c not in '0123456789abcdef' for c in id): raise ValueError('Invalid campaign ID')
    return Path(root)/'campaigns'/id


def read(root,id):
    record=json.loads((path(root,id)/'record.json').read_text())
    progress_path=path(root,id)/'progress.json'
    progress=json.loads(progress_path.read_text()) if progress_path.exists() else {}
    elapsed=record.get('elapsed_seconds',0.)
    if record['status']=='running' and record.get('started_at'):
        elapsed=max(0.,(datetime.now(timezone.utc)-datetime.fromisoformat(record['started_at'])).total_seconds())
    progress.update(elapsed_seconds=elapsed,budget_remaining_seconds=max(0.,record.get('budget_seconds',7200)-elapsed))
    if record['status'] not in ('running','queued'): progress['worker_status']='idle'
    record['progress']=progress
    if record.get('name')=='asr-comparison-en':
        from backend.lab_asr_campaign import comparison
        record['asr_comparison']=comparison(root,record)
    if record.get('name')=='diarization-comparison-en':
        from backend.lab_diarization import comparison
        record['diarization_comparison']=comparison(root,record)
    if record.get('name')=='speaker-assignment-followup-en':
        from backend.lab_diarization import comparison
        from backend.lab_followup import replay_summary,continuous_reporting
        record['diarization_comparison']=comparison(root,record)
        record['followup_comparison']=replay_summary(record)
        record['long_result']=continuous_reporting(root,record)
        if record.get('status')=='done' and record.get('long_result',{}).get('status')=='done':
            progress.update(cases_completed=1,cases_total=1)
        if record.get('started_at') and record.get('finished_at'):
            progress['wall_elapsed_seconds']=(datetime.fromisoformat(record['finished_at'])-datetime.fromisoformat(record['started_at'])).total_seconds()
    if record.get('name')=='diarization-replay-audit-en':
        from backend.lab_replay_audit import comparison
        record['audit_comparison']=comparison(record)
    return record


def update_progress(root,id,**fields):
    destination=path(root,id)/'progress.json'
    current=json.loads(destination.read_text()) if destination.exists() else {}
    current.update(fields,updated_at=now())
    atomic_json(destination,current)


ADVISOR_PROMPTS={
    'protocol':'Checklist metodologica generale per confronto tra attribuzione speaker baseline, refiner acustico, semantico temporale e combinato. Come evitare contaminazione gold, tuning su test e confronti su campioni diversi? Non sono forniti dati privati.',
    'calibration':'Checklist metodologica generale dopo calibrazione di un refiner speaker: congelamento finalista e soglie, astensioni, UNKNOWN, permutazioni etichette, errori introdotti e controllo deterministico per parola. Come distinguere evidenza insufficiente da miglioramento? Non sono forniti dati privati.',
    'final':'Checklist generale per audit finale di un esperimento speaker con deadline: interpretare confronti abbinati, reference incomplete, canali correlati, costo originale/replay e risultati parziali. Nessun tuning dopo valutazione e nessuna promozione automatica. Non sono forniti dati privati.'}


def sweep(root,id,key):
    if key not in {f'{c}-{t}' for c in (2,5) for t in (.85,.9,.95)}: raise ValueError('Invalid sweep')
    folder=path(root,id)/'sweeps'/key
    record=json.loads((folder/'report.json').read_text())
    from backend.lab import comparison_view
    record['comparison']=comparison_view({**record,'variants':VARIANTS})
    record.update(id=id,mode='frozen',selection='calibration',status='done' if len(paired(record['results'])[1])==6 else 'partial',
                  dataset=read(root,id)['datasets'][0],
                  details={row['case_key']:json.loads((folder/row['case_key']/'result.json').read_text()) for row in record['results']})
    for row in record['results']:
        record['details'][row['case_key']].update(dataset_id=row['dataset_id'],reference=load_dataset(Path(root),row['dataset_id'])[2])
    return record


def save(root,record): atomic_json(path(root,record['id'])/'record.json',record)


def prepare(root,name=NAME):
    """Validate existing files and metadata only. Never import model/application runtime."""
    if name not in (NAME,'asr-comparison-en','diarization-comparison-en','speaker-assignment-followup-en','diarization-replay-audit-en'): raise ValueError('Unknown campaign')
    root=Path(root); suite=json.loads((root/'suites/public-it-en.json').read_text())
    all_ds=[load_dataset(root,id)[0] for id in suite['dataset_ids']]
    selected=[]
    for split,(group,intervals) in INTERVALS.items():
        for interval in intervals:
            for channel in ('Mix-Headset','Array1-01'):
                matches=[d for d in all_ds if d.get('group')==group and d.get('split')==split and
                         d.get('channel')==channel and d.get('source_interval')==interval and d.get('language')=='en']
                if len(matches)!=1: raise ValueError(f'Campaign clip missing/ambiguous: {group} {interval} {channel}')
                d=matches[0]; _,audio,gold=load_dataset(root,d['id'])
                ref=root/'datasets'/d['id']/'reference.json'
                if not (gold.get('verified') and gold.get('words') and gold.get('turns') and gold.get('text')): raise ValueError('Campaign requires timed verified speaker gold')
                if any(not all(k in w for k in ('start','end','speaker')) for w in gold['words']): raise ValueError('Campaign gold words need real timings/speakers')
                if abs(d['duration']-55.5)>.01: raise ValueError('Campaign clip duration mismatch')
                if digest_file(audio)!=d['audio_sha256'] or digest_file(ref)!=d['reference_sha256']: raise ValueError('Campaign source hash mismatch')
                selected.append(copy.deepcopy(d))
    for i in range(0,len(selected),2):
        if selected[i]['reference_sha256']!=selected[i+1]['reference_sha256']:
            raise ValueError('Microphone pair must share identical timed reference')
    # Prior cropped smoke titles identify original canonical parent despite local crop offsets.
    evaluated=[d for d in selected if d['split']=='evaluation']
    exposed=[]
    for report in (root/'runs').glob('*/record.json'):
        r=json.loads(report.read_text())
        if r.get('campaign_id') or r.get('status') not in ('done','partial','degraded'): continue
        completed={row.get('dataset_id',r.get('dataset',{}).get('id')) for row in r.get('results',[])}
        completed.update(p['dataset_id'] for p in r.get('preparations',[]))
        for old in r.get('datasets',[r.get('dataset',{})]):
            if old.get('id') not in completed: continue
            for d in evaluated:
                if old.get('corpus')=='AMI' and old.get('title')==d['title'] and old.get('provenance',{}).get('source')==d.get('provenance',{}).get('source'):
                    exposed.append(d['id'])
    if exposed and name==NAME: raise ValueError('Evaluation intervals exposed in prior public smoke: '+','.join(sorted(set(exposed))))
    record={'id':uuid.uuid4().hex,'name':name,'created_at':now(),'status':'ready','owner_pid':None,
            'datasets':selected,'duration':sum(d['duration'] for d in selected),'pipeline':copy.deepcopy(PIPELINE),
            'variants':VARIANTS,'budget_seconds':7200,'phase_budget_seconds':1800,'resource_profile':'light',
            'criteria':CRITERIA,'future_asr':['large-v3','qwen3_asr'],'selection_note':'Fixed intervals; microphone pairs correlated; one held-out meeting',
            'phases':[],'locked':None,'advisor':[],'cancel_requested':False,'error':None}
    from backend.lab_download import DiskBudget
    DiskBudget(root).reserve(len(json.dumps(record).encode())+4096)
    if name=='asr-comparison-en':
        from backend.lab_asr_campaign import configure
        configure(record,root)
    if name=='diarization-comparison-en':
        from backend.lab_diarization import configure
        configure(record,root)
    if name=='speaker-assignment-followup-en':
        from backend.lab_followup import configure
        configure(record,root)
    if name=='diarization-replay-audit-en':
        from backend.lab_replay_audit import configure
        configure(record,root)
    save(root,record); return record


def paired(rows,variants=VARIANTS):
    valid={v:{(r['dataset_id'],r.get('repetition',1)) for r in rows if r['variant']==v and r['status']=='done'} for v in variants}
    slots=set.intersection(*valid.values()) if valid else set()
    return [r for r in rows if r['variant'] in variants and (r['dataset_id'],r.get('repetition',1)) in slots], sorted({id for id,_ in slots})


def assessment(rows,variant,criteria=CRITERIA):
    from backend.lab_metrics import aggregate
    matched,ids=paired(rows,['baseline','acoustic',variant])
    group={v:[r for r in matched if r['variant']==v] for v in ('baseline','acoustic',variant)}
    sums={v:aggregate(rs) for v,rs in group.items()}
    counts=Counter()
    for r in group[variant]:
        counts.update({k:v for k,v in (r.get('diagnostics') or {}).get('counts',{}).items() if v is not None})
    scored=counts['scored_changed_words']; precision=counts['correct_changed_words']/scored if scored else None
    reasons=[]; base=sums['baseline']; acoustic=sums['acoustic']; candidate=sums[variant]
    if not ids or any(sums[v]['wder'] is None for v in sums): reasons.append('insufficient_paired_gold')
    elif any(sums[v]['wder']-candidate['wder']<criteria['wder_gain'] for v in ('baseline','acoustic')): reasons.append('no_wder_gain')
    if scored<criteria['minimum_changed_words']: reasons.append('insufficient_changed_words')
    if precision is None or precision<criteria['precision']: reasons.append('correction_precision')
    if not counts['matched_words'] or counts['new_word_errors']/counts['matched_words']>criteria['new_error_rate']: reasons.append('new_errors')
    if candidate['der'] is None or base['der'] is None or candidate['der']-base['der']>criteria['maximum_der_increase']: reasons.append('product_der')
    # The deterministic word control must be evaluated on identical completed clips.
    controls=[{'metrics':r['word_control']['metrics'],'performance':r['performance']} for r in group['baseline']
              if (r.get('word_control') or {}).get('status')=='done']
    control=aggregate(controls)['wder'] if len(controls)==len(group['baseline']) and ids else None
    if control is None: reasons.append('word_control_unavailable')
    if control is not None and candidate['wder'] is not None and control<=candidate['wder']: reasons.append('word_control_explains_gain')
    return {'variant':variant,'promising':not reasons,'reasons':reasons,'paired_ids':ids,'aggregates':sums,
            'counts':dict(counts),'precision':precision,'word_control_wder':control,'claim':'exploratory; no production promotion'}


def request_start(root,id):
    from backend.lab_sources import exclusive
    path(root,id)
    with exclusive(Path(root),'campaign-start-'+id):
        r=read(root,id)
        if r['status']!='ready': raise ValueError('Campaign already started; prepare a new campaign')
        for frozen in r['datasets']:
            current,_,_=load_dataset(Path(root),frozen['id'])
            if any(current.get(k)!=frozen.get(k) for k in ('audio_sha256','reference_sha256','source_interval','split','group','channel')):
                raise ValueError('Prepared campaign source changed; prepare new manifest')
        r.update(status='queued',owner_pid=os.getpid()); save(root,r)
    return r


def cancel(root,id):
    from backend.lab_sources import exclusive
    path(root,id)
    with exclusive(Path(root),'campaign-start-'+id):
        r=read(root,id)
        if r['status'] in ('queued','running'): r['cancel_requested']=True; save(root,r)
    return {'status':r['status'],'cancel_requested':r['cancel_requested']}


def execute(root,id,context):
    if read(root,id)['name']=='diarization-replay-audit-en':
        from backend.lab_replay_audit import execute as execute_audit
        return execute_audit(root,id,context)
    if read(root,id)['name']=='speaker-assignment-followup-en':
        from backend.lab_followup import execute as execute_followup
        return execute_followup(root,id,context)
    if read(root,id)['name']=='diarization-comparison-en':
        from backend.lab_diarization import execute as execute_diarization
        return execute_diarization(root,id,context)
    if read(root,id)['name']=='asr-comparison-en':
        from backend.lab_asr_campaign import execute as execute_asr
        return execute_asr(root,id,context)
    from backend import lab
    from backend.lab_advisor import consult
    root=Path(root); job_id='campaign-'+id
    context.jobs[job_id]={'id':job_id,'segments':[],'status':'queued','cancel_requested':False}
    job=context.jobs[job_id]
    @context.heavy_job
    def work(_job_id):
        r=read(root,id)
        if r['status']!='queued': return
        started=time.monotonic(); deadline=started+r['budget_seconds']
        r.update(status='running',started_at=now()); save(root,r)
        def checkpoint():
            if read(root,id).get('cancel_requested'): job['cancel_requested']=True
            if job.get('cancel_requested'): raise RuntimeError('Campaign canceled')
            if time.monotonic()>=deadline: raise TimeoutError('Campaign global budget reached')
        def persist():
            # Never erase cancellation requested by another process.
            from backend.lab_sources import exclusive
            with exclusive(root,'campaign-start-'+id):
                r['cancel_requested']=r.get('cancel_requested') or read(root,id).get('cancel_requested',False)
                save(root,r)
        def advice(kind,phase_limit=None):
            checkpoint()
            available=min(deadline,phase_limit or deadline)-time.monotonic()
            if available<=0:
                r['advisor'].append({'checkpoint':kind,'status':'unavailable','reason':'phase budget exhausted'})
                persist(); return
            update_progress(root,id,activity='Consulenza Gemini · '+kind,worker_status='advisor',variant=None,clip=None)
            result=consult(path(root,id)/'advisor',kind,ADVISOR_PROMPTS[kind],timeout=min(120,available))
            r['advisor'].append({'checkpoint':kind,'status':result['status'],'model':result['model'],'seconds':result['seconds']}); persist(); checkpoint()
        def run_phase(number,split,parameters=None,variants=None,pipeline=None,mode='frozen',repetitions=1,ids=None,phase_deadline=None):
            checkpoint()
            stop=min(deadline,phase_deadline or time.monotonic()+r['phase_budget_seconds'])
            if stop<=time.monotonic(): raise TimeoutError('Campaign phase budget reached')
            body={'dataset_ids':ids or [d['id'] for d in r['datasets'] if d['split']==split],
                  'selection':'complete','variants':variants or VARIANTS,'parameters':parameters or {},
                  'pipeline':pipeline or r['pipeline'],'resource_profile':'light','mode':mode,'repetitions':repetitions,
                  'budget_seconds':max(1,stop-time.monotonic()),'notes':f'Campaign {id} phase {number}'}
            record=lab.prepare_run(body,context); record['campaign_id']=id; record['campaign_phase']=number
            atomic_json(lab.path_for(record['id'])/'record.json',record)
            phase={'number':number,'run_id':record['id'],'parameters':record['parameters'],'status':'running','kind':pipeline.get('diarization_model') if pipeline else mode,
                   'started_at':now(),'budget_seconds':body['budget_seconds']}
            r['phases'].append(phase); persist()
            update_progress(root,id,phase=number,run_id=record['id'],activity='Avvio fase',worker_status='idle',
                            clip=None,variant=None,cases_completed=0,cases_total=len(record['datasets'])*len(record['variants'])*repetitions,
                            paired_clips=0,clips_total=len(record['datasets']))
            from backend.lab_models import diarizer31_available
            if pipeline and pipeline.get('diarization_model')=='3.1' and not diarizer31_available():
                record.update(status='error',error='Pyannote 3.1 complete offline weights unavailable; no inference or download attempted')
                atomic_json(lab.path_for(record['id'])/'record.json',record)
            else: lab.execute_run(record['id'],context,external_job=job,external_deadline=stop)
            result=lab.read_record(record['id']); phase.update(status=result['status'],error=result.get('error'),elapsed=result.get('budget_elapsed_seconds'))
            if pipeline and pipeline.get('diarization_model')=='3.1' and result['status']=='error' and not result['results']:
                phase['status']='unavailable'
            phase['paired_ids']=paired(result['results'],variants or VARIANTS)[1]
            phase['assessment']=[assessment(result['results'],v,r['criteria']) for v in ('laya_temporal','acoustic_laya') if v in (variants or VARIANTS)]
            if mode=='complete':
                from backend.lab_metrics import aggregate
                matched,matched_ids=paired(result['results'],variants)
                phase['confirmation']={'paired_ids':matched_ids,'paired_repetitions':len(matched)//len(variants),
                                       'aggregates':{v:aggregate([row for row in matched if row['variant']==v]) for v in variants},
                                       'claim':'Paired full audio verification; no automatic promotion'}
            persist(); checkpoint(); return result,phase
        try:
            phase1_deadline=min(deadline,started+r['phase_budget_seconds'])
            advice('protocol',phase1_deadline)
            run_phase(1,'calibration',phase_deadline=phase1_deadline)
            phase2_deadline=min(deadline,time.monotonic()+r['phase_budget_seconds'])
            second,_=run_phase(2,'calibration',{'context_turns':5},phase_deadline=phase2_deadline)
            # Sweep sealed predictions in cheap workers; no model inference permitted.
            sweeps=[]
            for context_turns in (2,5):
                for threshold in (.85,.90,.95):
                    checkpoint()
                    if time.monotonic()>=phase2_deadline: break
                    params={'context_turns':context_turns,'semantic_confidence':threshold}
                    try: result=offline_sweep(root,r,params,context,min(deadline,phase2_deadline),job)
                    except TimeoutError: break
                    if result: sweeps.append(result)
            candidates=[s for s in sweeps if len(s['paired_ids'])==6 and any(a['promising'] for a in s['assessment'])]
            # Favor strongest gain, then default/short context. Evaluation never chooses configuration.
            candidates.sort(key=lambda s:(min(a['aggregates'][a['variant']]['wder'] for a in s['assessment'] if a['promising']),
                                          s['parameters']!={'context_turns':2,'semantic_confidence':.9},s['parameters']['context_turns']))
            r['locked']={'parameters':candidates[0]['parameters'] if candidates else {'context_turns':2,'semantic_confidence':.9},
                         'finalist':min((a for a in candidates[0]['assessment'] if a['promising']),key=lambda a:a['aggregates'][a['variant']]['wder'])['variant'] if candidates else None,
                         'reason':'calibration guardrails' if candidates else 'insufficient evidence; default retained','sweeps':sweeps}
            persist()
            permutation_check(root,r,context,job,min(deadline,phase2_deadline)); persist()
            advice('calibration',phase2_deadline)
            # Optional baseline only: existing ASR origin is reused and downloads remain offline.
            if time.monotonic()+60<phase2_deadline:
                run_phase(2,'calibration',variants=['baseline'],pipeline={**r['pipeline'],'diarization_model':'3.1'},phase_deadline=phase2_deadline)
            result,phase=run_phase(3,'evaluation',r['locked']['parameters'])
            phase4_deadline=min(deadline,time.monotonic()+r['phase_budget_seconds'])
            winners=[a for a in phase['assessment'] if a['variant']==r['locked']['finalist'] and a['promising'] and len(phase['paired_ids'])==6]
            if winners:
                winner=min(winners,key=lambda a:a['aggregates'][a['variant']]['wder'])
                ids=[d['id'] for d in r['datasets'] if d['split']=='evaluation' and d['source_interval']==[226.5,282.]]
                run_phase(4,'evaluation',r['locked']['parameters'],variants=['baseline',winner['variant']],mode='complete',repetitions=3,ids=ids,phase_deadline=phase4_deadline)
            else:
                run_phase(4,'evaluation',variants=['baseline'],pipeline={**r['pipeline'],'diarization_model':'3.1'},phase_deadline=phase4_deadline)
            # Finish detector/candidate/proposal/policy audit from paired saved results;
            # no inference and no further selection/tuning after held-out evaluation.
            matched,matched_ids=paired(result['results'])
            audit_report={'source_run':result['id'],'paired_ids':matched_ids,'variants':{},
                          'scope':'scoring only; microphone pairs correlated; one held-out meeting'}
            for variant in VARIANTS:
                rows=[row for row in matched if row['variant']==variant]
                names={k for row in rows for k in (row.get('diagnostics') or {}).get('counts',{})}
                audit_report['variants'][variant]={'clips':len(rows),'counts':{
                    k:sum(values) if (values:=[row['diagnostics']['counts'][k] for row in rows if (row.get('diagnostics') or {}).get('counts',{}).get(k) is not None]) else None for k in names}}
            atomic_json(path(root,id)/'diagnostic-audit.json',audit_report)
            r['diagnostic_audit']=audit_report;persist();checkpoint()
            advice('final',phase4_deadline)
            r['status']='done' if all(p['status'] in ('done','unavailable') for p in r['phases']) else 'partial'
        except BaseException as exc:
            r.update(status='canceled' if job.get('cancel_requested') else 'partial' if isinstance(exc,TimeoutError) else 'error',error=str(exc)[:1000])
        finally:
            r.update(finished_at=now(),elapsed_seconds=time.monotonic()-started); persist()
            update_progress(root,id,worker_status='idle',activity='Campagna '+r['status'])
    try: work(job_id)
    finally:
        context.jobs.pop(job_id,None)
        r=read(root,id)
        if r['status']=='queued' and job.get('stage')=='canceled': r['status']='canceled'; save(root,r)


def offline_sweep(root,record,parameters,context,deadline,job):
    """Score-only replay of existing raw cache. Missing cache remains unavailable."""
    from backend import lab
    from backend.refinement import RefinementConfig
    from dataclasses import asdict
    from backend.lab_suite import read_snapshot
    rows=[]
    source_runs=[p for p in record['phases'] if p['number'] in (1,2) and p.get('parameters',{}).get('context_turns')==parameters['context_turns'] and p.get('kind')=='frozen']
    if not source_runs: return None
    source=lab.read_record(source_runs[0]['run_id'])
    output_dir=path(root,record['id'])/'sweeps'/f"{parameters['context_turns']}-{parameters['semantic_confidence']}"
    update_progress(root,record['id'],phase=2,run_id=None,activity=f"Sweep · contesto {parameters['context_turns']} · soglia {parameters['semantic_confidence']}",
                    cases_completed=0,cases_total=len(source['results']),paired_clips=0,worker_status='idle')
    for summary in source['results']:
        if time.monotonic()>=deadline: break
        if summary['status']!='done': continue
        update_progress(root,record['id'],clip=summary['dataset_id'],variant=summary['variant'])
        original=lab.path_for(source['id'])/summary['case_key']
        request_path=original/'request.json'
        if not request_path.exists():
            # First freshly prepared baseline is copied without replay request; use snapshot preparation.
            prep=next((p for p in source.get('preparations',[]) if p['dataset_id']==summary['dataset_id']),None)
            if not prep: continue
            spec=json.loads((Path(root)/'snapshots'/prep['key']/'request.json').read_text())
            spec.update(snapshot=str(Path(root)/'snapshots'/prep['key']/'snapshot.json'),snapshot_key=prep['key'])
        else: spec=json.loads(request_path.read_text())
        if not spec.get('snapshot'): continue
        case=output_dir/summary['case_key'];case.mkdir(parents=True,exist_ok=True)
        spec.update(parameters=asdict(RefinementConfig(**parameters)),variant=summary['variant'],deadline=deadline,semantic_cache_only=True)
        result=lab.supervise(spec,case,context,job)
        from backend.lab_metrics import divergences
        reference=load_dataset(Path(root),summary['dataset_id'])[2]
        base=next(row['metrics'] for row in source['results'] if row['dataset_id']==summary['dataset_id'] and row['variant']=='baseline')
        outcomes=divergences(reference,result['baseline_segments'],result['segments'],result.get('baseline_speaker_mapping'),result['metrics'].get('speaker_mapping'))
        rows.append({**summary,'status':result['status'],'metrics':result['metrics'],'performance':result['performance'],
                     'warnings':result['warnings'],'changes':sum(d['changed'] for d in result['decisions']),
                     'analyzed':len({d['segment_id'] for d in result['decisions']}),
                     'abstentions':len({d['segment_id'] for d in result['decisions']} - {d['segment_id'] for d in result['decisions'] if d.get('accepted')}),
                     'outcomes':{name:sum(o['outcome']==name for o in outcomes) for name in ('correct_correction','wrong_correction','new_error','remaining_error','unscored')},
                     'delta':{k:result['metrics'][k]-base[k] if result['metrics'][k] is not None and base[k] is not None else None for k in ('wer','der','wder')},
                     'diagnostics':result['diagnostics'],'word_control':result['word_control']})
        update_progress(root,record['id'],cases_completed=sum(row['status']=='done' for row in rows),paired_clips=len(paired(rows)[1]))
    atomic_json(output_dir/'report.json',{'parameters':parameters,'results':rows,'aggregates':lab.group_results(rows)})
    return {'parameters':parameters,'report':str(output_dir.relative_to(path(root,record['id']))/'report.json'),
            'assessment':[assessment(rows,v) for v in ('laya_temporal','acoustic_laya')],
            'paired_ids':paired(rows)[1]}


def permutation_check(root,record,context,job,deadline):
    from backend import lab
    collected=[]
    for phase in record['phases']:
        if phase['number']!=1: continue
        source=lab.read_record(phase['run_id'])
        for row in source['results']:
            if row['variant']!='laya_temporal' or row['status']!='done': continue
            result=json.loads((lab.path_for(source['id'])/row['case_key']/'result.json').read_text())
            for item in result.get('raw_predictions',[]): collected.append(item)
    collected.sort(key=lambda i:i['key'])
    incoming=path(root,record['id'])/'permutations'
    incoming.mkdir(exist_ok=True)
    if collected and time.monotonic()<deadline:
        update_progress(root,record['id'],activity='Permutazioni etichette · massimo 10 trigger',worker_status='running',clip=None,variant=None)
        from backend.lab_permutation import supervise_permutations
        try: record['permutations']=supervise_permutations(collected[:10],incoming,context,job,deadline)
        except (RuntimeError,TimeoutError) as exc:
            record['permutations']={'status':'partial','reason':str(exc)}
    else: record['permutations']={'status':'unavailable','reason':'No completed raw predictions or phase budget exhausted'}


def export(root,id,format='json'):
    from backend import lab
    r=read(root,id)
    if r['name']=='diarization-replay-audit-en':
        from backend.lab_replay_audit import export as export_audit
        return export_audit(root,r,format)
    if r['name']=='speaker-assignment-followup-en':
        from backend.lab_followup import export as export_followup
        return export_followup(root,r,format)
    if r['name']=='diarization-comparison-en':
        from backend.lab_diarization import export as export_diarization
        return export_diarization(root,r,format)
    if format=='json':
        r['runs']={p['run_id']:lab.read_record(p['run_id']) for p in r['phases']}
        for run in r['runs'].values():
            run['details']={row['case_key']:json.loads((lab.path_for(run['id'])/row['case_key']/'result.json').read_text()) for row in run['results']}
        r['sweep_details']=[sweep(root,id,f"{s['parameters']['context_turns']}-{s['parameters']['semantic_confidence']}") for s in (r.get('locked') or {}).get('sweeps',[])]
        r['advisor_details']=[json.loads(p.read_text()) for p in (path(root,id)/'advisor').glob('*.json')]
        return json.dumps(r,ensure_ascii=False,indent=2)
    if format!='csv': raise ValueError('Format json/csv')
    buffer=io.StringIO();writer=csv.DictWriter(buffer,fieldnames=['campaign_id','phase','run_id','dataset_id','variant','status','metrics_json','diagnostics_json','performance_json','provenance_json','word_control_json','timestamp_diagnostics_json','asr_comparison_json'])
    writer.writeheader()
    for phase in r['phases']:
        run=lab.read_record(phase['run_id'])
        for row in run['results']:
            detail=json.loads((lab.path_for(run['id'])/row['case_key']/'result.json').read_text())
            writer.writerow({'campaign_id':id,'phase':phase['number'],'run_id':run['id'],'dataset_id':row['dataset_id'],
                             'variant':row['variant'],'status':row['status'],'metrics_json':json.dumps(row['metrics']),
                             'diagnostics_json':json.dumps(row.get('diagnostics')),'performance_json':json.dumps(row['performance']),
                             'word_control_json':json.dumps(row.get('word_control')),
                             'timestamp_diagnostics_json':json.dumps(row.get('timestamp_diagnostics')),
                             'asr_comparison_json':json.dumps(r.get('asr_comparison')) if r.get('name')=='asr-comparison-en' else '',
                             'provenance_json':json.dumps({'pipeline':run['pipeline'],'parameters':run['parameters'],'version':run['version'],
                                                         'resources':run.get('resources'),'budget_seconds':run.get('budget_seconds'),
                                                         'snapshot_key':detail.get('snapshot_key'),'semantic_model_info':detail.get('semantic_model_info'),
                                                         'dataset':next(d for d in r['datasets'] if d['id']==row['dataset_id'])})})
    return buffer.getvalue()
