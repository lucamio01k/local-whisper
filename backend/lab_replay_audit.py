"""Model-free replay audit. Inputs immutable; human timing probes isolated."""
import copy
import csv
import io
import json
import time
from pathlib import Path
from backend.storage import atomic_json, digest_file
from backend.lab_suite import read_snapshot
from backend.diarization_resources import policy, preflight

NAME = 'diarization-replay-audit-en'
FOLLOWUP = 'fb0c9f6c2dd54e99a3a57bddad75572b'
ASR_CAMPAIGN = '7af096132cd84c6d97415cdf5e8a403f'
ASRS = ('turbo', 'v3', 'qwen')
MODELS = ('community-1', 'nemotron-3')
PRECISIONS = ('segments', 'words')
RULES = {'version': 'replay-audit-v1', 'short_turn_seconds': 1., 'minimum_words': 100,
         'minimum_timed_gold_coverage': .5, 'best_worst_limit': 5,
         'overlap': 'positive overlap with different-speaker gold word',
         'boundary': 'different-speaker gold word starts strictly inside this word'}


def identity():
    return {name: digest_file(Path(__file__).parent / name) for name in
            ('quality.py', 'lab_metrics.py', 'lab_diarization.py', 'lab_replay_audit.py')}


def configure(r, root):
    root = Path(root)
    source_path = root/'campaigns'/FOLLOWUP/'record.json'
    old = json.loads(source_path.read_text())
    if old['status'] != 'done':
        raise ValueError('Completed source followup required')
    selected = {d['id']: d for d in r['datasets']}
    old_ds = {d['id']: d for d in old['datasets']}
    for id, ds in selected.items():
        if id not in old_ds or any(ds[k] != old_ds[id][k] for k in ('audio_sha256', 'reference_sha256')):
            raise ValueError('Source dataset mismatch')
    r.update(budget_seconds=900, phase_budget_seconds=300, phase_count=3,
             variants=list(PRECISIONS), future_asr=[], asr_sources=copy.deepcopy(old['asr_sources']),
             turn_sources={}, assignment_results=[], probe_results=[], exclusions=[], mappings={},
             worker_performance=[], rules=copy.deepcopy(RULES), adapter_identity=identity(),
             resources=policy('scoring'), runtime='replay only; no models loaded',
             selection_note='Previously explored AMI train/development; correlated microphone pairs; no promotion',
             criteria={'minimum_common_words':100,'minimum_timed_gold_coverage':.5},
             source_records={str(source_path):digest_file(source_path)})
    for row in old['turn_results']:
        if row['status'] != 'done' or row['dataset_id'] not in selected:
            continue
        p=source_path.parent/'turns'/row['case_key']/'result.json'
        r['turn_sources'][row['dataset_id']+':'+row['diarizer']]={
            'path':str(p), 'sha256':row['turns_sha256'], 'original':copy.deepcopy(row)}
    asr_path=root/'campaigns'/ASR_CAMPAIGN/'record.json'
    prior=json.loads(asr_path.read_text());r['source_records'][str(asr_path)]=digest_file(asr_path)
    for phase in prior['phases']:
        if phase.get('asr_id')!='v3' or phase['number'] not in (1,3):
            continue
        p=root/'runs'/phase['run_id']/'record.json';run=json.loads(p.read_text())
        r['source_records'][str(p)]=digest_file(p)
        for prep in run.get('preparations',[]):
            if prep['dataset_id'] not in selected:
                continue
            key=prep['asr_key'];snapshot=root/'asr-origins'/key/'snapshot.json'
            ds=next(d for d in run['datasets'] if d['id']==prep['dataset_id'])
            if ds['audio_sha256']!=selected[ds['id']]['audio_sha256']:
                raise ValueError('V3 audio differs')
            r['asr_sources'][ds['id']+':v3']={'path':str(snapshot),'key':key,
                'sha256':digest_file(snapshot) if snapshot.exists() else None,
                'pipeline':run['pipeline'],'identity':run.get('asr_identity'),'campaign_id':ASR_CAMPAIGN}
    advisor=Path(__file__).parent.parent/'docs/lab/advisors/replay-audit/protocol.json'
    if advisor.exists():
        value=json.loads(advisor.read_text());value['budget_included']=False
        atomic_json(root/'campaigns'/r['id']/'advisor/protocol.json',value)
        r['advisor'].append({k:value.get(k) for k in ('checkpoint','status','model','effective_model','seconds','budget_included')})


def verified(source, snapshot=False):
    if not source or not source.get('sha256'):
        raise ValueError('Missing saved source')
    if digest_file(source['path'])!=source['sha256']:
        raise ValueError('Saved source hash changed')
    return read_snapshot(source['path'],source['key']) if snapshot else json.loads(Path(source['path']).read_text())


def readiness(root,r):
    from backend.lab_dataset import load_dataset
    errors=[];excluded={}
    if r['adapter_identity']!=identity():errors.append('Frozen audit implementation changed; prepare new campaign')
    for ds in r['datasets']:
        try:
            _,audio,gold=load_dataset(Path(root),ds['id'])
            if digest_file(audio)!=ds['audio_sha256'] or digest_file(Path(root)/'datasets'/ds['id']/'reference.json')!=ds['reference_sha256']:
                raise ValueError('Audio/reference changed')
        except (OSError,ValueError) as exc:errors.append(str(exc))
        for model in MODELS:
            key=ds['id']+':'+model
            try:verified(r['turn_sources'].get(key))
            except (OSError,ValueError) as exc:excluded[key]=str(exc)
        for asr in ASRS:
            key=ds['id']+':'+asr
            try:
                v=verified(r['asr_sources'].get(key),True)
                if not v.get('asr_segments'):raise ValueError('Empty ASR origin')
            except (OSError,ValueError) as exc:excluded[key]=str(exc)
    monitor=preflight()
    if not monitor['available']:errors.append('Scoring memory monitor unavailable')
    return {'ready':not errors,'errors':errors,'excluded_sources':excluded,'models_loaded':False,
            'downloads':False,'asr_origins':len(r['asr_sources']),'turn_sources':len(r['turn_sources']),
            'resources':r['resources'],'memory_monitor':monitor}


def mapping_for(gold,turns,duration):
    from backend.refinement import labeled_turns
    from backend.lab_metrics import evaluate
    labeled,_=labeled_turns(turns)
    return evaluate(gold,[{'start':a,'end':b,'speaker':s,'text':''} for a,b,s in labeled['standard']],duration)['speaker_mapping']


def gold_categories(gold,duration):
    from backend.lab_metrics import normalized
    from backend.quality import valid_interval
    words=gold.get('words',[]);result={};index=0
    for w in words:
        categories=[]
        if valid_interval(w) and w['end']<=duration+.001:
            other=[v for v in words if valid_interval(v) and v.get('speaker')!=w.get('speaker')]
            overlap=any(v['start']<w['end'] and v['end']>w['start'] for v in other)
            boundary=any(w['start']<v['start']<w['end'] for v in other)
            midpoint=(w['start']+w['end'])/2
            short=any(s==w.get('speaker') and b-a<=RULES['short_turn_seconds'] and a<=midpoint<b for a,b,s in gold.get('turns',[]))
            categories=['overlap' if overlap else 'single_speaker','cross_boundary' if boundary else 'no_boundary',
                        'short_turn' if short else 'other_turn']
        for _ in normalized(w['word']):
            result[index]=categories;index+=1
    return result


def diagnostic_counts(labels,categories):
    result={}
    for index,value in labels.items():
        for category in categories.get(int(index),[]):
            row=result.setdefault(category,{'words':0,'errors':0})
            row['words']+=1;row['errors']+=value['predicted']!=value['expected']
    return result


def human_probes(gold,turns,duration,mapping):
    """Gold speaker never enters assignment; scoring keeps original gold index."""
    from backend.quality import assign_speakers,valid_interval
    from backend.lab_metrics import normalized
    inputs=[];targets=[];index=0;eligible=0
    for word in gold.get('words',[]):
        tokens=normalized(word['word']);mid=(word.get('start',0)+word.get('end',0))/2 if valid_interval(word) else None
        okay=(gold.get('verified') and valid_interval(word) and word['start']>=0 and word['end']<=duration+.001
              and word.get('speaker') not in (None,'UNKNOWN') and any(a<=mid<b for a,b in gold.get('uem',[[0,duration]])))
        if okay:
            # Only the three allowed fields cross the assignment boundary.
            w={k:word[k] for k in ('word','start','end')}
            inputs.append({'start':w['start'],'end':w['end'],'text':w['word'],'words':[w]})
            targets.append((list(range(index,index+len(tokens))),word['speaker']));eligible+=len(tokens)
        index+=len(tokens)
    assigned=assign_speakers(inputs,turns['standard'],turns.get('exclusive'),'words')
    labels={};unassigned=0
    if len(assigned)!=len(inputs):raise ValueError('Human probe count changed')
    for (ids,expected),segment in zip(targets,assigned):
        predicted=mapping.get(segment.get('speaker'))
        unassigned+=len(ids) if segment.get('speaker') in (None,'UNKNOWN') else 0
        for i in ids:labels[i]={'expected':expected,'predicted':predicted}
    errors=sum(v['expected']!=v['predicted'] for v in labels.values())
    return {'segments':assigned,'probe_input':inputs,'labels':labels,'words':eligible,'errors':errors,
            'unassigned_words':unassigned,'reference_words':index,'coverage':eligible/index if index else None,
            'wder':errors/eligible if eligible else None,'label':'Controllo diagnostico con tempi umani',
            'not_production':True,'not_a_guaranteed_bound':True,
            'diagnostics':diagnostic_counts(labels,gold_categories(gold,duration))}


def worker(spec):
    """Only scoring imports, no main/engine/runner or model loading."""
    from backend import lab_diarization as diar
    from backend.lab_dataset import load_dataset
    root=Path(spec['root']);base=Path(spec['directory']);r=json.loads((root/'campaigns'/spec['campaign_id']/'record.json').read_text())
    ds=next(d for d in r['datasets'] if d['id']==spec['dataset_id'])
    _,audio,gold=load_dataset(root,ds['id'])
    if digest_file(audio)!=ds['audio_sha256'] or digest_file(root/'datasets'/ds['id']/'reference.json')!=ds['reference_sha256']:raise ValueError('Dataset hash changed')
    started=time.monotonic();rows=[];mappings={};exclusions=[]
    def check():
        if time.monotonic()>=spec['deadline'] or time.time()>=spec['wall_deadline']:raise TimeoutError('Audit worker deadline')
    def retain(row,detail):
        detail.update(dataset_id=ds['id'],reference=gold,**{k:row[k] for k in ('diarizer','case_key')})
        atomic_json(root/'campaigns'/r['id']/'cases'/(row['case_key']+'.json'),detail)
        atomic_json(base/'rows'/(row['case_key']+'.json'),row);rows.append(row)
    for model in MODELS:
        check();slot=ds['id']+':'+model
        try:
            origin=r['turn_sources'].get(slot);native=verified(origin);turns=native['turns']
            mapping=mapping_for(gold,turns,ds['duration']) if spec['phase']==1 else r['mappings'].get(slot)
            if mapping is None:raise ValueError('Frozen phase-1 mapping unavailable')
        except (ValueError,OSError) as exc:
            exclusions.append({'source':slot,'reason':str(exc)});continue
        mappings[slot]=mapping;atomic_json(base/'mappings.json',mappings)
        if spec['phase']==2:
            check();start=time.monotonic();value=human_probes(gold,turns,ds['duration'],mapping);key=ds['id']+'-'+model+'-human'
            retain({'dataset_id':ds['id'],'diarizer':model,'case_key':key,'status':'done','precision':'human',
                    **{k:value[k] for k in ('words','errors','unassigned_words','reference_words','coverage','wder','diagnostics')},
                    'performance':{'total_seconds':time.monotonic()-start,'peak_ram_bytes':None}},
                   {**value,'mapping':mapping,'turns':turns,'turn_origin':origin})
            continue
        for asr in ASRS:
            check();slot_asr=ds['id']+':'+asr
            try:source=verified(r['asr_sources'].get(slot_asr),True)
            except (ValueError,OSError) as exc:
                exclusions.append({'source':slot_asr,'reason':str(exc)});continue
            original=source['asr_segments'];baseline=None
            for precision in PRECISIONS:
                check();start=time.monotonic();value=diar.assignment(gold,original,turns,ds['duration'],precision,mapping)
                if baseline is None:baseline=value
                if value['metrics']['wer']!=baseline['metrics']['wer']:raise ValueError('Replay changed WER')
                key=ds['id']+'-'+model+'-'+asr+'-'+precision
                outcomes={'correct_corrections':0,'new_errors':0,'changed_words':0}
                common=set(value['labels'])&set(baseline['labels'])
                for i in common:
                    a=value['labels'][i];b=baseline['labels'][i]
                    if a['predicted']!=b['predicted']:
                        outcomes['changed_words']+=1
                        outcomes['correct_corrections']+=b['predicted']!=b['expected'] and a['predicted']==a['expected']
                        outcomes['new_errors']+=b['predicted']==b['expected'] and a['predicted']!=a['expected']
                row={k:v for k,v in value.items() if k not in ('segments','scoring_segments')}
                row.update(dataset_id=ds['id'],diarizer=model,asr_id=asr,precision=precision,status='done',case_key=key,
                    outcomes=outcomes,performance={'total_seconds':time.monotonic()-start,'refiner_seconds':0.,'peak_ram_bytes':None})
                row['diagnostics']=diagnostic_counts(row['labels'],gold_categories(gold,ds['duration']))
                retain(row,{**value,'source':original,'turns':turns,'mapping':mapping,'asr_origin':r['asr_sources'][slot_asr],
                    'turn_origin':origin,'outcomes':outcomes,'original_asr_performance':source.get('performance') or {k:source.get(k) for k in ('original_asr_seconds','pipeline_metrics','original_asr_peak_ram_bytes')},
                    'original_turns_performance':native['performance']})
    atomic_json(base/'exclusions.json',exclusions)
    return {'status':'done','rows':rows,'mappings':mappings,'exclusions':exclusions,
            'performance':{'total_seconds':time.monotonic()-started,'refiner_seconds':0.,'peak_ram_bytes':0}}


def paired_stats(rows):
    from backend.lab_diarization import common_speaker
    return common_speaker(rows)


def comparison(r):
    from backend.lab_metrics import aggregate
    from backend.lab_diarization import common_speaker
    output=[];probes=[];native=[];best_worst=[]
    for split in ('calibration','evaluation'):
        for channel in ('all','Mix-Headset','Array1-01'):
            ids={d['id'] for d in r['datasets'] if d['split']==split and (channel=='all' or d['channel']==channel)}
            selected=[v for v in r['assignment_results'] if v['dataset_id'] in ids]
            configs=[(m,a,p) for m in MODELS for a in ASRS for p in PRECISIONS]
            full=set.intersection(*({v['dataset_id'] for v in selected if (v['diarizer'],v['asr_id'],v['precision'])==c} for c in configs))
            common_all={id:paired_stats([v for v in selected if v['dataset_id']==id]) for id in full}
            timed_all={id:common_speaker([v for v in selected if v['dataset_id']==id],'timed_labels') for id in full}
            for asr in ASRS:
                ars=[v for v in selected if v['asr_id']==asr]
                paired=set.intersection(*({v['dataset_id'] for v in ars if (v['diarizer'],v['precision'])==(m,p)} for m in MODELS for p in PRECISIONS))
                common={id:paired_stats([v for v in ars if v['dataset_id']==id]) for id in paired}
                timed={id:common_speaker([v for v in ars if v['dataset_id']==id],'timed_labels') for id in paired}
                for model in MODELS:
                    for precision in PRECISIONS:
                        rs=[v for v in ars if v['dataset_id'] in paired and v['diarizer']==model and v['precision']==precision]
                        stats=aggregate([{**v,'performance':{**v['performance'],'peak_ram_bytes':0}} for v in rs])
                        stats.update(split=split,channel=channel,asr_id=asr,diarizer=model,precision=precision,paired_clips=len(paired),all_asr_paired_clips=len(full))
                        for prefix,group in (('common',common),('timed',timed),('all_asr',common_all),('all_asr_timed',timed_all)):
                            chosen=[v for v in rs if v['dataset_id'] in group];scores=[group[v['dataset_id']]['scores'][v['case_key']] for v in chosen]
                            den=sum(v['words'] for v in scores);num=sum(v['errors'] for v in scores)
                            stats.update({prefix+'_words':den,prefix+'_errors':num,prefix+'_wder':num/den if den else None})
                        for key in ('assignment_counts','outcomes'):
                            fields=('direct_timed_words','inherited_words','segment_fallback_words') if key=='assignment_counts' else ('correct_corrections','new_errors','changed_words')
                            stats[key]={k:sum(v[key][k] for v in rs) for k in fields}
                        stats['diagnostics']={cat:{k:sum(v['diagnostics'].get(cat,{}).get(k,0) for v in rs) for k in ('words','errors')} for cat in ('overlap','single_speaker','cross_boundary','no_boundary','short_turn','other_turn')}
                        output.append(stats)
            for model in MODELS:
                rs=[v for v in r['probe_results'] if v['dataset_id'] in ids and v['diarizer']==model]
                den=sum(v['words'] for v in rs);num=sum(v['errors'] for v in rs);ref=sum(v['reference_words'] for v in rs)
                probes.append({'split':split,'channel':channel,'diarizer':model,'clips':len(rs),'words':den,'errors':num,'reference_words':ref,
                    'wder':num/den if den else None,'coverage':den/ref if ref else None,'unassigned_words':sum(v['unassigned_words'] for v in rs),
                    'diagnostics':{cat:{k:sum(v['diagnostics'].get(cat,{}).get(k,0) for v in rs) for k in ('words','errors')} for cat in ('overlap','single_speaker','cross_boundary','no_boundary','short_turn','other_turn')}})
                native_ids={id for id in ids if all(id+':'+m in r['mappings'] for m in MODELS)}
                sources=[r['turn_sources'][id+':'+model]['original'] for id in native_ids]
                metrics={}
                for key in ('transcript_025','transcript_0','words_025','words_0'):
                    ms=[v['native_metrics'][key] for v in sources if v['native_metrics'].get(key)]
                    den=sum(v['speaker_seconds'] for v in ms);num=sum(v['error_seconds'] for v in ms)
                    metrics[key]={'der':num/den if den else None,'speaker_seconds':den,'error_seconds':num,
                        **{k:sum(v[k] for v in ms) for k in ('confusion_seconds','missed_seconds','false_alarm_seconds')}}
                native.append({'split':split,'channel':channel,'diarizer':model,'clips':len(sources),'metrics':metrics,'cost_origin':'historical; not rerun'})
    for split in ('calibration','evaluation'):
        for asr in ASRS:
            cases=[]
            for ds in r['datasets']:
                if ds['split']!=split:continue
                for model in MODELS:
                    pair=[v for v in r['assignment_results'] if v['dataset_id']==ds['id'] and v['asr_id']==asr and v['diarizer']==model]
                    if len(pair)!=2:continue
                    common=paired_stats(pair)['scores'];b=next(v for v in pair if v['precision']=='segments');a=next(v for v in pair if v['precision']=='words')
                    cases.append({'dataset_id':ds['id'],'diarizer':model,'baseline_case':b['case_key'],'word_case':a['case_key'],
                        'delta_errors':common[a['case_key']]['errors']-common[b['case_key']]['errors'],'words':common[a['case_key']]['words']})
            best_worst.append({'split':split,'asr_id':asr,'best':sorted([v for v in cases if v['delta_errors']<0],key=lambda v:(v['delta_errors'],v['dataset_id'],v['diarizer']))[:5],
                              'worst':sorted([v for v in cases if v['delta_errors']>0],key=lambda v:(-v['delta_errors'],v['dataset_id'],v['diarizer']))[:5]})
    recommendations=[]
    for asr in ASRS:
        rows=[v for v in output if v['split']=='evaluation' and v['channel']=='all' and v['asr_id']==asr];deltas=[];sufficient=True
        for model in MODELS:
            pair={v['precision']:v for v in rows if v['diarizer']==model};b=pair['segments'];a=pair['words']
            sufficient &= a['paired_clips']==6 and a['common_words']>=100 and a['reference_words']>0 and a['timed_words']/a['reference_words']>=.5
            deltas.append(None if a['common_wder'] is None else a['common_wder']-b['common_wder'])
        choice='insufficient_evidence'
        if sufficient and all(v is not None and v<0 for v in deltas):choice='words'
        elif sufficient and all(v is not None and v>0 for v in deltas):choice='segments'
        recommendations.append({'asr_id':asr,'recommendation':choice,'sufficient':bool(sufficient),'deltas':deltas,'exploratory':True})
    full=set.intersection(*({v['dataset_id'] for v in r['assignment_results'] if (v['diarizer'],v['asr_id'],v['precision'])==(m,a,p)} for m in MODELS for a in ASRS for p in PRECISIONS))
    return {'reporting_version':'paired-native-v1','matrix':output,'probes':probes,'native':native,'best_worst':best_worst,'recommendations':recommendations,'paired_clips':len(full)}


def execute(root,id,context):
    from backend import lab,lab_campaign as campaign
    root=Path(root);base=campaign.path(root,id);job_id='campaign-'+id
    job={'id':job_id,'status':'queued','segments':[],'cancel_requested':False};context.jobs[job_id]=job
    @context.heavy_job
    def run(_):
        r=campaign.read(root,id)
        if r['status']!='queued':return
        begin=time.monotonic();wall=time.time();r.update(status='running',started_at=campaign.now())
        def elapsed():return max(time.monotonic()-begin,time.time()-wall)
        def save():r.pop('audit_comparison',None);campaign.save(root,r)
        def check():
            if campaign.read(root,id).get('cancel_requested'):job['cancel_requested']=True
            if job['cancel_requested']:raise RuntimeError('Campaign canceled')
            if elapsed()>=r['budget_seconds']:raise TimeoutError('Global replay deadline')
        def ingest(folder,phase):
            target=r['assignment_results'] if phase==1 else r['probe_results'];keys={v['case_key'] for v in target}
            for p in sorted((folder/'rows').glob('*.json')):
                value=json.loads(p.read_text())
                if value['case_key'] not in keys:target.append(value);keys.add(value['case_key'])
            p=folder/'mappings.json'
            if p.exists():r['mappings'].update(json.loads(p.read_text()))
            p=folder/'exclusions.json'
            if p.exists():r['exclusions'].extend(json.loads(p.read_text()))
            save()
        try:
            ready=readiness(root,r)
            if not ready['ready']:raise ValueError('; '.join(ready['errors']))
            r['excluded_sources']=ready['excluded_sources'];save()
            for phase,total in ((1,144),(2,24)):
                start=time.monotonic();start_wall=time.time();failed=False
                campaign.update_progress(root,id,phase=phase,activity='Matrice replay' if phase==1 else 'Controllo diagnostico con tempi umani',cases_completed=0,cases_total=total,clips_total=12)
                for ds in r['datasets']:
                    check()
                    if max(time.monotonic()-start,time.time()-start_wall)>=300:failed=True;break
                    folder=base/'scoring'/str(phase)/ds['id'];folder.mkdir(parents=True,exist_ok=True)
                    remaining=min(300-max(time.monotonic()-start,time.time()-start_wall),r['budget_seconds']-elapsed())
                    campaign.update_progress(root,id,clip=ds['id'],variant='replay; no models')
                    try:
                        result=lab.supervise({'operation':'replay_audit','root':str(root),'campaign_id':id,'dataset_id':ds['id'],'phase':phase,
                            'directory':str(folder),'resources':r['resources'],'deadline':time.monotonic()+remaining,'wall_deadline':time.time()+remaining},folder,context,job)
                        r['worker_performance'].append({'phase':phase,'dataset_id':ds['id'],'performance':result['performance']})
                    except (RuntimeError,TimeoutError) as exc:
                        failed=True;r['exclusions'].append({'phase':phase,'dataset_id':ds['id'],'reason':str(exc)});check()
                    finally:ingest(folder,phase)
                    target=r['assignment_results'] if phase==1 else r['probe_results']
                    campaign.update_progress(root,id,cases_completed=len(target),paired_clips=comparison(r)['paired_clips'])
                count=len(r['assignment_results'] if phase==1 else r['probe_results'])
                r['phases'].append({'number':phase,'status':'done' if count==total and not failed else 'partial','completed':count,'expected':total});save()
            check();phase_start=elapsed();campaign.update_progress(root,id,phase=3,activity='Diagnostica e audit Gemini',worker_status='advisor',cases_completed=0,cases_total=1)
            r['audit_comparison']=comparison(r)
            from backend.lab_advisor import consult
            value=consult(base/'advisor','final','Audit metodologico generale: replay tre ASR su due diarizzatori salvati; intersezioni lessicali comuni, sonde indipendenti con tempi umani senza speaker gold in input; costi storici separati, dati AMI esplorativi. Come leggere errori e fallback senza attribuire causalita non dimostrata? Nessun dato privato o codice.',timeout=max(1,min(75,300-(elapsed()-phase_start),r['budget_seconds']-elapsed())),model='Gemini 3.8 Flash (High)')
            r['advisor'].append({k:value.get(k) for k in ('checkpoint','status','model','effective_model','seconds')});check()
            r['phases'].append({'number':3,'status':'done'});r['status']='done' if all(v['status']=='done' for v in r['phases']) else 'partial'
        except BaseException as exc:
            r.update(status='canceled' if job['cancel_requested'] else 'partial' if isinstance(exc,TimeoutError) else 'error',error=str(exc)[:1000])
        finally:
            r.update(elapsed_seconds=elapsed(),monotonic_elapsed_seconds=time.monotonic()-begin,finished_at=campaign.now());save()
            campaign.update_progress(root,id,activity='Audit '+r['status'],worker_status='idle',cases_completed=1 if r['status']=='done' else 0,cases_total=1)
    try:run(job_id)
    finally:context.jobs.pop(job_id,None)


def case(root,id,key):
    from backend.lab_campaign import path
    if not isinstance(key,str) or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in key):raise ValueError('Invalid case key')
    return json.loads((path(root,id)/'cases'/(key+'.json')).read_text())


def export(root,r,format):
    from backend.lab_campaign import path
    if format=='json':
        return json.dumps({**r,'details':{v['case_key']:case(root,r['id'],v['case_key']) for v in r['assignment_results']+r['probe_results']},
            'advisor_details':[json.loads(p.read_text()) for p in (path(root,r['id'])/'advisor').glob('*.json')]},ensure_ascii=False,indent=2)
    if format!='csv':raise ValueError('Format json/csv')
    buffer=io.StringIO();writer=csv.DictWriter(buffer,fieldnames=['dataset_id','diarizer','asr_id','precision','status','metrics','diagnostics','outcomes','assignment_counts','performance','provenance'])
    writer.writeheader()
    for value in r['assignment_results']+r['probe_results']:
        row={k:value.get(k) for k in writer.fieldnames}
        if value['precision']=='human':row['metrics']={k:value[k] for k in ('words','errors','unassigned_words','reference_words','coverage','wder')}
        row['provenance']={'campaign_id':r['id'],'dataset':next(d for d in r['datasets'] if d['id']==value['dataset_id']),
            'asr_origin':r['asr_sources'].get(value['dataset_id']+':'+str(value.get('asr_id'))),
            'turn_origin':r['turn_sources'].get(value['dataset_id']+':'+value['diarizer']),'rules':r['rules'],'implementation':r['adapter_identity']}
        writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    return buffer.getvalue()
