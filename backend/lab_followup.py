"""Frozen assignment ablation, CPU diarizer control and continuous native run."""
import copy
import json
import time
from pathlib import Path
from backend import lab_diarization as diar
from backend.storage import atomic_json,digest_file
from backend.lab_suite import read_snapshot
from backend.diarization_resources import policy,ResourceError

NAME='speaker-assignment-followup-en'
SOURCE='bad83cfaa4804349b7c48dca8354aafb'


class PreparationBudget:
    def __init__(self,root,work):
        from backend.lab_download import DiskBudget
        self.root=Path(root);work=Path(work);work.mkdir(parents=True,exist_ok=True)
        baseline_file=work/'budget_baseline.json'
        if not baseline_file.exists():atomic_json(baseline_file,{'bytes':DiskBudget(self.root).used()-DiskBudget(work).used()})
        self.baseline=json.loads(baseline_file.read_text())['bytes']
    def reserve(self,amount):
        from backend.lab_download import DiskBudget
        current=DiskBudget(self.root);current.reserve(amount)
        if current.used()-self.baseline+amount>100_000_000:raise ValueError('100 MB additional preparation budget exceeded')


def adapter_identity():
    from backend.quality import PIPELINE_VERSION
    base=Path(__file__).parent
    return {'version':PIPELINE_VERSION,**{f:digest_file(base/f) for f in ('quality.py','lab_metrics.py','lab_diarization.py')}}


def configure(r,root):
    diar.configure(r,root)
    source=Path(root)/'campaigns'/SOURCE/'record.json'
    r.update(replay_results=[],replay_sources={},long_preparation={'status':'not_prepared'},long_result=None,
             devices={'community-1':'cpu','nemotron-3':'metal'},variants=['segments','words_legacy','words'],
             adapter_identity=adapter_identity(),phase_limits={'1':300,'2':900,'3':300})
    if source.exists():
        old=json.loads(source.read_text())
        for row in old['turn_results']:
            if row['diarizer']=='nemotron-3' and row['status']=='done':
                p=source.parent/'turns'/row['case_key']/'result.json'
                if digest_file(p)!=row['turns_sha256']:raise ValueError('Saved native turn hash mismatch')
                r['replay_sources'][row['dataset_id']]={'path':str(p),'sha256':digest_file(p),'source_campaign':SOURCE}
    r['reference_note']+='; continuous run uses one global mapping for every 120 s window'


def prepare_long(root,id):
    """Explicit asset preparation only; no model imports or inference."""
    import subprocess
    from backend import lab_campaign as campaign
    from backend.lab_sources import AMI,ami_reference,canonical_clip,exclusive
    from backend.lab_download import download
    from backend.lab_dataset import audio_duration
    root=Path(root);r=campaign.read(root,id)
    if r['name']!=NAME or r['status']!='ready':raise ValueError('Prepared followup campaign required')
    if r.get('long_preparation',{}).get('status')=='done':return r['long_preparation']
    work=root/'followup-preparation'/id;work.mkdir(parents=True,exist_ok=True)
    budget=PreparationBudget(root,work)
    with exclusive(root,'followup-assets'):
        try:
            raw=download(AMI+'ES2003a/audio/ES2003a.Array1-01.wav',work/'ES2003a.Array1-01.wav',budget,60_000_000)
            archive=download('https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip',work/'ami_manual.zip',budget,30_000_000)
            expected=r['datasets'][0]['provenance']['annotation_sha256']
            if digest_file(archive)!=expected:raise ValueError('AMI annotation hash changed')
            if audio_duration(raw)<660:raise ValueError('Continuous source shorter than 660 seconds')
            # Verify downloaded source against already frozen first Array excerpt.
            first=next(d for d in r['datasets'] if d['group']=='ES2003' and d['channel']=='Array1-01' and d['source_interval']==[60.,115.5])
            probe=work/'probe.wav';budget.reserve(55.5*32000+100000)
            subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-ss','60.0','-i',str(raw),'-t','55.5','-ar','16000','-ac','1','-c:a','pcm_s16le',str(probe)],check=True,timeout=60)
            if digest_file(probe)!=first['audio_sha256']:raise ValueError('Recovered audio differs from frozen source')
            probe.unlink();gold=ami_reference(archive,'ES2003a')
            budget.reserve(600*32000+len(json.dumps(gold).encode())+100000)
            provenance={**first['provenance'],'title':'ES2003a Array1-01 continuous 60–660 s','source_audio_sha256':digest_file(raw),'annotation_sha256':digest_file(archive)}
            ds=canonical_clip(root,raw,gold,provenance,60.,660.)
            r['long_preparation']={'status':'done','dataset':ds,'additional_peak_budget':100_000_000,'source_audio_sha256':digest_file(raw),'annotation_sha256':digest_file(archive)}
            for p in list(work.iterdir()):
                if p.is_file():p.unlink()  # Only files owned by this explicit preparation.
        except (OSError,ValueError,subprocess.SubprocessError) as exc:
            r['long_preparation']={'status':'skipped','reason':str(exc),'partial_downloads':str(work)}
        r.pop('diarization_comparison',None);r.pop('followup_comparison',None);campaign.save(root,r)
    return r['long_preparation']


def readiness(root,r):
    ready=diar.readiness(root,r)
    if r.get('adapter_identity')!=adapter_identity():ready['errors'].append('Frozen assignment adapter changed; prepare new followup')
    for source in r.get('replay_sources',{}).values():
        if digest_file(source['path'])!=source['sha256']:ready['errors'].append('Saved diarization source changed')
    long=r.get('long_preparation',{})
    if long.get('status')=='done':
        from backend.lab_dataset import load_dataset
        ds,audio,gold=load_dataset(Path(root),long['dataset']['id'])
        if digest_file(audio)!=long['dataset']['audio_sha256'] or digest_file(Path(root)/'datasets'/ds['id']/'reference.json')!=long['dataset']['reference_sha256']:ready['errors'].append('Continuous source changed')
    ready.update(ready=not ready['errors'],long_preparation=long.get('status'),replay_turn_sources=len(r.get('replay_sources',{})))
    return ready


def replay_summary(r):
    from backend.lab_metrics import aggregate
    output=[]
    for split in ('calibration','evaluation'):
        for channel in ('all','Mix-Headset','Array1-01'):
            ids={d['id'] for d in r['datasets'] if d['split']==split and (channel=='all' or d['channel']==channel)}
            for asr in ('turbo','qwen'):
                rows=[v for v in r['replay_results'] if v['dataset_id'] in ids and v['asr_id']==asr]
                paired=set.intersection(*({v['dataset_id'] for v in rows if v['precision']==p} for p in ('segments','words_legacy','words')))
                rows=[v for v in rows if v['dataset_id'] in paired];common={};timed={}
                for ds in paired:
                    group=[v for v in rows if v['dataset_id']==ds]
                    common[ds]=diar.common_speaker(group);timed[ds]=diar.common_speaker(group,'timed_labels')
                for precision in ('segments','words_legacy','words'):
                    selected=[v for v in rows if v['precision']==precision]
                    stats=aggregate([{**v,'performance':{**v['performance'],'peak_ram_bytes':0}} for v in selected])
                    stats.update(split=split,channel=channel,asr_id=asr,precision=precision,paired_clips=len(paired))
                    for prefix,group in (('',common),('timed_',timed)):
                        den=sum(group[v['dataset_id']]['scores'][v['case_key']]['words'] for v in selected)
                        num=sum(group[v['dataset_id']]['scores'][v['case_key']]['errors'] for v in selected)
                        stats.update({prefix+'common_words':den,prefix+'common_errors':num,prefix+'common_wder':num/den if den else None})
                    stats['assignment_counts']={k:sum(v['assignment_counts'][k] for v in selected) for k in ('direct_timed_words','inherited_words','segment_fallback_words')}
                    stats['outcomes']={k:sum(v['outcomes'][k] for v in selected) for k in ('correct_corrections','new_errors','changed_words')}
                    output.append(stats)
    return output


def long_scores(gold,turns,duration):
    from backend.lab_metrics import annotation
    from pyannote.metrics.diarization import DiarizationErrorRate
    from pyannote.core import Timeline,Segment
    if not gold.get('verified') or not gold.get('turns'):return {'mapping':None,'windows':[],'reason':'gold_unavailable'}
    uem=gold.get('uem',[[0,duration]])
    mapping=DiarizationErrorRate().optimal_mapping(annotation(gold['turns']),annotation(turns),uem=Timeline([Segment(a,b) for a,b in uem]))
    windows=[]
    for start in range(0,int(duration),120):
        stop=min(start+120,duration);ref={**gold,'uem':[[max(a,start),min(b,stop)] for a,b in uem if max(a,start)<min(b,stop)]}
        windows.append({'start':start,'end':stop,'speaker_count':len({s for a,b,s in turns if a<stop and b>start}),
                        'metrics':{key:diar.native_score(ref,turns,duration,collar,word,mapping) for key,collar,word in (
                            ('transcript_025',.25,False),('transcript_0',0,False),('words_025',.25,True),('words_0',0,True))}})
    return {'mapping':mapping,'windows':windows,'mapping_scope':'entire continuous file; fixed for all windows'}


def execute(root,id,context):
    from backend import lab,lab_campaign as campaign
    from backend.lab_dataset import load_dataset
    from backend.refinement import labeled_turns
    root=Path(root);base=campaign.path(root,id);job_id='campaign-'+id
    job={'id':job_id,'status':'queued','segments':[],'cancel_requested':False};context.jobs[job_id]=job
    @context.heavy_job
    def run(_):
        r=campaign.read(root,id);r.pop('diarization_comparison',None);r.pop('followup_comparison',None)
        if r['status']!='queued':return
        begin=time.monotonic();deadline=begin+r['budget_seconds'];r.update(status='running',started_at=campaign.now(),blocked_models={})
        def save():campaign.save(root,r)
        def check(stop=deadline):
            if campaign.read(root,id).get('cancel_requested'):job['cancel_requested']=True
            if job['cancel_requested']:raise RuntimeError('Campaign canceled')
            if time.monotonic()>=min(stop,deadline):raise TimeoutError('Followup deadline reached')
        def progress(**kw):campaign.update_progress(root,id,**kw)
        def mapping_for(gold,turns,duration):
            labeled,_=labeled_turns(turns)
            return diar.evaluate(gold,[{'start':a,'end':b,'speaker':s,'text':''} for a,b,s in labeled['standard']],duration)['speaker_mapping']
        def infer(ds,model,folder,stop,smoke=False,long=False):
            check(stop);folder.mkdir(parents=True,exist_ok=True)
            return lab.supervise({'operation':'diarizer_turns','root':str(root),'dataset_id':ds['id'],'diarizer':model,
                'device':r['devices'][model],'smoke_seconds':10 if smoke else None,
                'resources':{**policy(model),**({'record_memory_series':True} if long else {})},'deadline':stop},folder,context,job)
        def replay(ds,model,turns,precisions,target,prefix,stop):
            gold=load_dataset(root,ds['id'])[2];mapping=mapping_for(gold,turns,ds['duration'])
            for asr in ('turbo','qwen'):
                origin=r['asr_sources'].get(ds['id']+':'+asr)
                if not origin or ds['id']+':'+asr in r.get('skipped_asr_origins',{}):continue
                if digest_file(origin['path'])!=origin['sha256']:raise ValueError('ASR origin changed')
                source_payload=read_snapshot(origin['path'],origin['key']);source=source_payload['asr_segments'];baseline=None
                for precision in precisions:
                    check(stop);key=ds['id']+'-'+model+'-'+asr+'-'+precision.replace('_','-')+prefix;progress(clip=ds['id'],variant=model+'/'+asr+'/'+precision)
                    started=time.monotonic();value=diar.assignment(gold,source,turns,ds['duration'],precision,mapping)
                    if baseline is None:baseline=value
                    if value['metrics']['wer']!=baseline['metrics']['wer']:raise ValueError('Assignment changed WER')
                    outcomes={'correct_corrections':0,'new_errors':0,'changed_words':0}
                    for i in set(value['labels'])&set(baseline['labels']):
                        b=baseline['labels'][i];a=value['labels'][i]
                        if b['predicted']!=a['predicted']:
                            outcomes['changed_words']+=1;outcomes['correct_corrections']+=b['predicted']!=b['expected'] and a['predicted']==a['expected'];outcomes['new_errors']+=b['predicted']==b['expected'] and a['predicted']!=a['expected']
                    detail={**value,'source':source,'reference':gold,'turns':turns,'mapping':mapping,'asr_origin':origin,'outcomes':outcomes}
                    detail['original_asr_performance']=source_payload.get('performance') or {k:source_payload.get(k) for k in ('original_asr_seconds','pipeline_metrics','original_asr_peak_ram_bytes')}
                    if prefix:detail['original_turns_performance']=json.loads(Path(r['replay_sources'][ds['id']]['path']).read_text()).get('performance')
                    else:detail['current_turns_performance']=next((v['performance'] for v in r['turn_results'] if v['dataset_id']==ds['id'] and v['diarizer']==model and v['status']=='done'),None)
                    if prefix:detail['frozen_turns_origin']=r['replay_sources'][ds['id']]
                    atomic_json(base/'cases'/(key+'.json'),detail)
                    target.append({k:v for k,v in value.items() if k not in ('segments','scoring_segments') } | {
                        'case_key':key,'dataset_id':ds['id'],'diarizer':model,'asr_id':asr,'precision':precision,'status':'done','outcomes':outcomes,
                        'performance':{'total_seconds':time.monotonic()-started,'refiner_seconds':0.,'peak_ram_bytes':None}})
                    save();progress(cases_completed=len(target))
        try:
            ready=readiness(root,r)
            if not ready['ready']:raise ValueError('; '.join(ready['errors']))
            r['skipped_asr_origins']=ready.get('skipped_origins',{});save()
            stop=min(deadline,time.monotonic()+300);progress(phase=1,activity='Replay segmento / parola precedente / parola corretta',cases_completed=0,cases_total=72,worker_status='scoring')
            try:
                for ds in r['datasets']:
                    src=r['replay_sources'].get(ds['id'])
                    if not src:continue
                    turns=json.loads(Path(src['path']).read_text())['turns']
                    replay(ds,'nemotron-3',turns,('segments','words_legacy','words'),r['replay_results'],'-replay',stop)
                r['phases'].append({'number':1,'status':'done'})
            except TimeoutError:check();r['phases'].append({'number':1,'status':'partial'})
            save();stop=min(deadline,time.monotonic()+900);progress(phase=2,activity='Community-1 CPU / Nemotron Metal',cases_completed=0,cases_total=24,worker_status='idle')
            try:
                try:r['cpu_smoke']=infer(r['datasets'][0],'community-1',base/'cpu-smoke',min(stop,time.monotonic()+180),True)
                except (RuntimeError,TimeoutError) as exc:
                    check();r['blocked_models']['community-1']={'reason':getattr(exc,'reason','smoke_failed'),'error':str(exc),**getattr(exc,'details',{})};save()
                for ds in r['datasets']:
                    for model in diar.MODELS:
                        check(stop);key=ds['id']+'-'+model;progress(clip=ds['id'],variant=model)
                        if model in r['blocked_models']:
                            r['turn_results'].append({'dataset_id':ds['id'],'diarizer':model,'case_key':key,'status':'skipped','reason':r['blocked_models'][model]['reason']});save();continue
                        try:
                            folder=base/'turns'/key;v=infer(ds,model,folder,stop);gold=load_dataset(root,ds['id'])[2];turns=v['turns']['standard']
                            regions=gold.get('uem',[[0,ds['duration']]])
                            expected=len({s for a,b,s in gold['turns'] if any(a<y and b>x for x,y in regions)});predicted=len({s for a,b,s in turns if any(a<y and b>x for x,y in regions)})
                            r['turn_results'].append({'dataset_id':ds['id'],'diarizer':model,'case_key':key,'status':'done','performance':v['performance'],'device':v['turns']['device'],
                                'turns_sha256':digest_file(folder/'result.json'),'speaker_count':{'expected':expected,'predicted':predicted,'correct':expected==predicted,'absolute_error':abs(expected-predicted)},
                                'native_metrics':{k:diar.native_score(gold,turns,ds['duration'],c,w) for k,c,w in [('transcript_025',.25,False),('transcript_0',0,False),('words_025',.25,True),('words_0',0,True)]}});save()
                            replay(ds,model,v['turns'],('segments','words'),r['assignment_results'],'',stop)
                        except ResourceError as exc:
                            r['blocked_models'][model]={'reason':exc.reason,**exc.details};r['turn_results'].append({'dataset_id':ds['id'],'diarizer':model,'case_key':key,'status':'error','reason':exc.reason,'performance':exc.details});save()
                        except RuntimeError as exc:
                            check()
                            if any(v['case_key']==key for v in r['turn_results']):r.setdefault('replay_errors',[]).append({'dataset_id':ds['id'],'diarizer':model,'error':str(exc)})
                            else:r['turn_results'].append({'dataset_id':ds['id'],'diarizer':model,'case_key':key,'status':'error','error':str(exc)})
                            save()
                        progress(cases_completed=len(r['turn_results']),cases_total=24,paired_clips=diar.comparison(root,r)['paired_clips'],clips_total=12)
                r['phases'].append({'number':2,'status':'done' if all(v['status']=='done' for v in r['turn_results']) else 'partial'})
            except TimeoutError:check();r['phases'].append({'number':2,'status':'partial'})
            save();stop=min(deadline,time.monotonic()+300);progress(phase=3,activity='Nemotron continuo · 600 secondi audio',cases_completed=0,cases_total=1,worker_status='idle')
            prepared=r.get('long_preparation',{})
            if 'nemotron-3' in r['blocked_models']:
                r['long_result']={'status':'skipped','reason':'nemotron-3 blocked: '+r['blocked_models']['nemotron-3']['reason']}
            elif prepared.get('status')=='done':
                try:
                    ds=prepared['dataset'];v=infer(ds,'nemotron-3',base/'long',stop,long=True);gold=load_dataset(root,ds['id'])[2]
                    r['long_result']={'status':'done','dataset_id':ds['id'],'performance':v['performance'],**long_scores(gold,v['turns']['standard'],ds['duration'])}
                    atomic_json(base/'cases'/(ds['id']+'-long.json'),{'dataset_id':ds['id'],'reference':gold,'turns':v['turns'],'segments':[]})
                except (RuntimeError,TimeoutError) as exc:
                    check();r['long_result']={'status':'partial','reason':getattr(exc,'reason',str(exc)),**getattr(exc,'details',{})}
            else:r['long_result']={'status':'skipped','reason':prepared.get('reason','continuous audio not prepared')}
            r['phases'].append({'number':3,'status':r['long_result']['status']});save()
            from backend.lab_advisor import consult
            check();progress(activity='Audit finale Gemini',worker_status='advisor')
            advisor=consult(base/'advisor','final','Audit generale: corrispondenza testo/parole verificata senza cambiare tempi, replay abbinati vecchio/nuovo, diarizzatori CPU/Metal con risorse diverse, prova continua con mapping unico e campione AMI non indipendente. Come distinguere miglioramento tecnico da qualità e copertura? Nessun codice o dato privato.',timeout=min(75,max(1,deadline-time.monotonic())),model='Gemini 3.8 Flash (High)')
            r['advisor'].append({k:advisor.get(k) for k in ('status','checkpoint','model','effective_model','seconds')});check()
            r['status']='done' if all(p['status']=='done' for p in r['phases']) else 'partial'
        except BaseException as exc:r.update(status='canceled' if job['cancel_requested'] else 'partial' if isinstance(exc,TimeoutError) else 'error',error=str(exc)[:1000])
        finally:
            r.update(elapsed_seconds=time.monotonic()-begin,finished_at=campaign.now());save();progress(activity='Campagna '+r['status'],worker_status='idle')
    try:run(job_id)
    finally:context.jobs.pop(job_id,None)


def continuous_reporting(root,r):
    """Derived observed peaks; never rewrite sealed inference output."""
    result=copy.deepcopy(r.get('long_result'))
    raw=Path(root)/'campaigns'/r['id']/'long'/'result.json'
    if result and result.get('performance') and raw.exists():
        native=json.loads(raw.read_text()).get('turns',{})
        perf=result['performance']
        for key in ('peak_ram_bytes','peak_footprint_bytes'):
            values=[v for v in (perf.get(key),native.get(key)) if v is not None]
            perf[key]=max(values) if values else None
        perf['native_memory_samples']=native.get('memory_samples')
        perf['memory_reporting_note']='Observed maximum of outer and native monitors; trace may be sparse; 250 ms is target sampling interval, not guaranteed coverage.'
    return result


def export(root,r,format):
    combined={**r,'assignment_results':r['replay_results']+r['assignment_results']}
    payload=diar.export(root,combined,format)
    base=Path(root)/'campaigns'/r['id'];long=continuous_reporting(root,r)
    raw=base/'long'/'result.json'
    detail=base/'cases'/((long or {}).get('dataset_id','')+'-long.json')
    if format=='json':
        result=json.loads(payload)
        result['long_result']=long
        result['continuous_detail']=json.loads(detail.read_text()) if detail.exists() else None
        result['continuous_native']=json.loads(raw.read_text()) if raw.exists() else None
        return json.dumps(result,ensure_ascii=False,indent=2)
    import csv,io
    buffer=io.StringIO(payload);fields=next(csv.reader(buffer))
    output=io.StringIO();output.write(payload)
    if long:
        writer=csv.DictWriter(output,fieldnames=fields)
        writer.writerow({'dataset_id':long.get('dataset_id'),'diarizer':'nemotron-3','precision':'continuous',
            'status':long['status'],'reason':long.get('reason'),'native_metrics':json.dumps(long.get('windows')),
            'performance':json.dumps(long.get('performance')),'provenance':json.dumps(r.get('long_preparation'))})
    return output.getvalue()
