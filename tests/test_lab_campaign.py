"""Campaign readiness and experiment contracts; fake workers/models only."""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

os.environ['LOCAL_WHISPER_LAB_WORKER']='1'
from backend import lab, lab_campaign as campaign
from backend.lab_semantic_cache import predictions, RawResolver, fingerprint
from backend.lab_suite import asr_key, seal_snapshot
from backend.lab_diagnostics import audit, word_control
from backend.lab_permutation import compare
from backend.refinement import Resolution, SpeakerRefiner, RefinementConfig, refine, Evidence
from backend.storage import atomic_json, digest_file


def segment(speaker=None, id=1, start=0., text='hello', **kwargs):
    return {'id':id,'start':start,'end':start+1,'text':text,'speaker':speaker,
            'words':[{'word':text,'start':start+.1,'end':start+.8,'speaker':speaker}],**kwargs}


class Fake(SpeakerRefiner):
    name='fixture'
    def __init__(self,resolution=None):
        self.calls=[]; self.closed=False
        self.resolution=resolution or Resolution('A',.96,{'A':.96,'B':.01,'UNKNOWN':.03},'fixture','semantic_context')
    def resolve(self,e): self.calls.append(copy.deepcopy(e)); return self.resolution
    def close(self): self.closed=True


def fixture_suite(root):
    ds=[]
    for split,(group,intervals) in campaign.INTERVALS.items():
        for interval in intervals:
            for channel in ('Mix-Headset','Array1-01'):
                id=fingerprint([split,interval,channel])[:32]; folder=root/'datasets'/id
                folder.mkdir(parents=True); audio=folder/'audio.wav';audio.write_bytes(id.encode())
                reference={'verified':True,'text':'hello','turns':[[0,1,'gold']],
                           'words':[{'word':'hello','start':.1,'end':.8,'speaker':'gold'}]}
                atomic_json(folder/'reference.json',reference)
                d={'id':id,'audio':'audio.wav','duration':55.5,'language':'en','group':group,'split':split,
                   'channel':channel,'source_interval':interval,'title':f'{group}a {channel} {interval[0]}',
                   'corpus':'AMI','verified':True,'gold':dict(text=True,turns=True,words=True),
                   'scenario':'EN clean meeting','original':True,'provenance':{'source':group+'/'+channel},
                   'audio_sha256':digest_file(audio),'reference_sha256':digest_file(folder/'reference.json')}
                atomic_json(folder/'dataset.json',d); ds.append(d)
    atomic_json(root/'suites/public-it-en.json',{'id':'public-it-en','dataset_ids':[d['id'] for d in ds]})
    return ds


def scored_rows(datasets,evaluation=False):
    rows=[]
    for d in datasets:
        for v,errors in {'baseline':40,'acoustic':30,'laya_temporal':15 if evaluation else 10,'acoustic_laya':5 if evaluation else 15}.items():
            metrics={'wer':0.,'wder':errors/100,'der':.1,'reference_words':100,'word_errors':0,
                     'aligned_correct_words':100,'speaker_word_errors':errors,
                     'der_detail_seconds':{'total':1.,'confusion':.1,'missed detection':0,'false alarm':0}}
            rows.append({'dataset_id':d['id'],'variant':v,'status':'done','metrics':metrics,'repetition':1,
                         'case_key':d['id']+'-'+v,'performance':{'total_seconds':1.,'refiner_seconds':.1,'peak_ram_bytes':100},
                         'diagnostics':{'counts':{'matched_words':100,'new_word_errors':0,'scored_changed_words':20,'correct_changed_words':20}},
                         'word_control':{'status':'done','metrics':{**metrics,'wder':.25,'speaker_word_errors':25}}})
    return rows


class CacheContracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.segs=[segment(),segment('B',2,1,'bye')]
        self.turns={'standard':[[0,.5,'A'],[.5,2,'B']],'exclusive':None}
        self.identity={'model':'fake','sdk':'1','audio_sha256':'audio1','prompt':'1'}
    def tearDown(self): self.temp.cleanup()
    def predict(self,params=None,fake=None,**kw):
        f=fake or Fake()
        out=predictions(self.segs,self.turns,params or {},f,self.identity,self.root,**kw)
        self.assertTrue(f.closed); return out,f

    def test_thresholds_reuse_context_model_prompt_audio_invalidate(self):
        first,f=self.predict();self.assertEqual(len(f.calls),1)
        for threshold in (.85,.9,.95):
            replay,f=self.predict({'semantic_confidence':threshold,'decision_margin':.2,'change_confidence':.9})
            self.assertFalse(f.calls);self.assertEqual(first[0]['key'],replay[0]['key'])
            self.assertEqual(first[0]['inference_seconds'],replay[0]['inference_seconds'])
        # Another utterance is part of semantic context and must invalidate.
        self.segs[1]['text']='changed'
        context,f=self.predict();self.assertEqual(len(f.calls),1);self.assertNotEqual(first[0]['key'],context[0]['key'])
        for key in ('model','sdk','audio_sha256','prompt'):
            self.identity[key]+='changed';_,f=self.predict();self.assertEqual(len(f.calls),1)
        self.assertNotIn('semantic_confidence',json.dumps(first[0]['input']))
        self.assertNotIn('gold',json.dumps(first[0]['input']))

    def test_unknown_sealed_but_errors_and_missing_only_explicit(self):
        unknown=Fake(Resolution('UNKNOWN',.98,{'UNKNOWN':.98,'A':.01,'B':.01},'fixture','semantic_context'))
        first,_=self.predict(fake=unknown)
        second,f=self.predict(cache_only=True);self.assertFalse(f.calls)
        self.assertEqual(second[0]['resolution']['speaker'],'UNKNOWN')
        self.identity['model']='missing'
        result,f=self.predict(cache_only=True);self.assertFalse(f.calls)
        self.assertEqual(result[0]['resolution']['reason'],'refiner_failed')
        self.assertFalse((self.root/'semantic-cache'/result[0]['key'][:2]/(result[0]['key']+'.json')).exists())
        unavailable=Fake(Resolution(reason='model_unavailable'))
        result,_=self.predict(fake=unavailable);self.assertEqual(result[0]['resolution']['reason'],'model_unavailable')

    def test_tampered_cache_rejected_and_model_closed(self):
        items,_=self.predict();key=items[0]['key'];p=self.root/'semantic-cache'/key[:2]/(key+'.json')
        p.write_text('{}');f=Fake()
        with self.assertRaisesRegex(ValueError,'modified'): self.predict(fake=f)
        self.assertTrue(f.closed)

    def test_mixed_cache_cost_does_not_duplicate_model_load(self):
        from backend.lab_worker import semantic_costs
        costs=semantic_costs([{'cache_hit':True,'inference_seconds':22.,'model_load_seconds':20.},
                              {'cache_hit':False,'inference_seconds':13.,'model_load_seconds':10.}])
        self.assertEqual(costs['cache_original_seconds'],22.)
        self.assertEqual(costs['equivalent_load_seconds'],20.)
        self.assertEqual(costs['saved_equivalent_seconds'],12.)

    def test_temporal_only_support_combination_all_raw_and_original_context(self):
        raw,f=self.predict()
        prior=[{'segment_id':1,'accepted':True,'changed':True}]
        standalone,ds=refine(self.segs,self.turns,RawResolver(raw),RefinementConfig(),semantic=True)
        combined,cs=refine(self.segs,self.turns,RawResolver(raw),RefinementConfig(),prior=prior,semantic=True)
        self.assertEqual(standalone[0]['speaker'],'A');self.assertTrue(ds[0]['accepted'])
        self.assertFalse(cs);self.assertIsNone(combined[0]['speaker'])
        self.assertEqual(f.calls[0].following[0]['text'],'bye')
        self.assertIsNone(self.segs[0]['speaker'])
        # No temporal/acoustic support cannot establish identity by text alone.
        out,ds=refine([segment()],{'standard':[[2,3,'A']],'exclusive':None},Fake(Resolution('A',.96,{'A':.96},'fixture')),RefinementConfig(),semantic=True)
        self.assertIsNone(out[0]['speaker']);self.assertEqual(ds[0]['policy'],'no_independent_speaker_support')


class DiagnosticContracts(unittest.TestCase):
    def gold(self): return {'verified':True,'text':'hello','turns':[[0,1,'gold']], 'words':[{'word':'hello','start':.1,'end':.8,'speaker':'gold'}]}
    def test_detector_miss_candidate_oracle_and_confirmations(self):
        # Wrong but temporally consistent: detector misses error; gold never triggers inference.
        base=[segment('Speaker 1')]; turns={'standard':[[0,1,'x']],'exclusive':None}
        d=audit(self.gold(),base,base,turns,{}, {'Speaker 1':'wrong'},[])
        self.assertEqual(d['counts']['missed_error_words'],1);self.assertFalse(d['cases'][0]['detected'])
        base=[segment(None)]
        d=audit(self.gold(),base,base,turns,{}, {'Speaker 1':'wrong'},[])
        self.assertFalse(d['cases'][0]['candidate_covered']);self.assertEqual(d['counts']['unrepresentable_candidate_cases'],1)
        d=audit(self.gold(),base,[segment('Speaker 1')],turns,{}, {'Speaker 1':'gold'},
                [{'segment_id':1,'accepted':True,'changed':True}])
        self.assertEqual(d['counts']['correct_changed_words'],1);self.assertEqual(d['counts']['oracle_reducible_word_errors'],1)
        base=[segment('Speaker 1',speaker_candidates=['Speaker 2'])]
        turns={'standard':[[0,.6,'x'],[.6,1,'y']],'exclusive':None}
        d=audit(self.gold(),base,base,turns,{}, {'Speaker 1':'gold'},[{'segment_id':1,'accepted':True,'changed':False}])
        self.assertEqual(d['counts']['confirmations'],1);self.assertEqual(d['counts']['scored_changed_words'],0)

    def test_overlap_timing_missing_reference_and_policy_blocks(self):
        gold=self.gold();gold['turns'].append([.2,.7,'other'])
        decision={'segment_id':1,'accepted':False,'changed':False,'proposal':'Speaker 1','confidence':.8,'threshold':.9,
                  'scores':{'Speaker 1':.8,'Speaker 2':.7},'margin_threshold':.15,'policy':'below_threshold_or_margin'}
        turns={'standard':[[0,.5,'x'],[.5,1,'y']],'exclusive':None}
        d=audit(gold,[segment()],[segment()],turns,{}, {'Speaker 1':'gold'},[decision])
        self.assertEqual(d['counts']['temporal_valid_words'],0);self.assertTrue(d['cases'][0]['mixed_or_overlap'])
        self.assertEqual(d['cases'][0]['blocks'],['threshold','margin'])
        d=audit({},[segment()],[segment()],turns,{},None,[])
        self.assertFalse(d['available']);self.assertIsNone(d['counts']['matched_words'])
        self.assertEqual(word_control(gold,[segment(words=[])],turns,1)['status'],'unavailable')
        self.assertEqual(word_control(gold,[segment(words=[{'word':'hello','start':.1,'end':.8,'timing_issue':'bad'}])],turns,1)['status'],'unavailable')

    def test_fixed_mapping_new_errors_and_word_control(self):
        gold=self.gold(); turns={'standard':[[0,1,'x']],'exclusive':None}
        d=audit(gold,[segment('Speaker 1')],[segment('Speaker 2')],turns,{}, {'Speaker 1':'gold','Speaker 2':'other'},[])
        self.assertEqual(d['counts']['new_word_errors'],1);self.assertEqual(d['counts']['incorrect_changed_words'],1)
        c=word_control(gold,[segment()],turns,1,{'Speaker 1':'wrong'})
        self.assertEqual(c['metrics']['wder'],1)

    def test_permutations_restore_labels_and_candidate_order(self):
        incoming={'input':{'candidates':['A','B'],'state':{'previous':[],'current':{'text':'hello'},'next':[]}},
                  'segment_id':1,'resolution':{'speaker':'A','confidence':.96,'scores':{'A':.96,'B':.01},'refiner':'fake'},'temporal_support':{'A':1}}
        class Equivariant(Fake):
            def resolve(self,e):
                winner=max(e.temporal,key=e.temporal.get)
                return Resolution(winner,.96,{c:.96 if c==winner else .01 for c in e.candidates})
        rows=compare(incoming,Equivariant());self.assertEqual(len(rows),2)
        self.assertTrue(all(not r['changed_proposal'] and not r['changed_acceptance'] for r in rows))
        self.assertTrue(rows[1]['candidate_order_reversed'])


class CampaignContracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.ds=fixture_suite(self.root)
        self.patch=patch.object(lab,'LAB_DIR',self.root);self.patch.start()
        self.ctx=SimpleNamespace(jobs={},heavy_job=lambda f:f,load_config=lambda:{},
             WHISPER_MODELS={'large-v3-turbo'},PERFORMANCE_PROFILES={'balanced'},DIARIZATION_DEVICES={'auto'})
    def tearDown(self): self.patch.stop();self.temp.cleanup()
    def test_prepare_hash_pairs_and_no_model_import_or_execution(self):
        with patch.object(lab,'execute_run') as run,patch('backend.lab_models.LayaSpeakerRefiner') as model:
            r=campaign.prepare(self.root)
        run.assert_not_called();model.assert_not_called()
        self.assertEqual(r['status'],'ready');self.assertEqual(len(r['datasets']),12);self.assertEqual(r['duration'],666)
        self.assertEqual(r['pipeline']['glossary'],'');self.assertEqual(r['future_asr'],['large-v3','qwen3_asr'])
        (self.root/'datasets'/self.ds[0]['id']/'audio.wav').write_bytes(b'tamper')
        with self.assertRaisesRegex(ValueError,'modified'): campaign.prepare(self.root)

    def test_exposure_only_actual_results_both_microphones_correlated(self):
        d=next(d for d in self.ds if d['split']=='evaluation')
        p=self.root/'runs'/('0'*32)/'record.json';r={'id':'0'*32,'status':'partial','dataset':d,'datasets':[d],'results':[]}
        atomic_json(p,r);self.assertEqual(campaign.prepare(self.root)['status'],'ready')
        r['results']=[{'dataset_id':d['id'],'status':'done'}];atomic_json(p,r)
        with self.assertRaisesRegex(ValueError,'exposed'): campaign.prepare(self.root)

    def test_explicit_start_cancel_and_export_ready_no_execute(self):
        r=campaign.prepare(self.root)
        self.assertEqual(json.loads(campaign.export(self.root,r['id']))['status'],'ready')
        self.assertIn('provenance_json',campaign.export(self.root,r['id'],'csv'))
        self.assertEqual(campaign.request_start(self.root,r['id'])['status'],'queued')
        with self.assertRaises(ValueError): campaign.request_start(self.root,r['id'])
        campaign.cancel(self.root,r['id'])
        with patch('backend.lab_advisor.consult') as advisor,patch.object(lab,'execute_run') as run:
            campaign.execute(self.root,r['id'],self.ctx)
        advisor.assert_not_called();run.assert_not_called();self.assertFalse(self.ctx.jobs)
        self.assertEqual(campaign.read(self.root,r['id'])['status'],'canceled')

    def test_start_revalidates_frozen_metadata(self):
        r=campaign.prepare(self.root);d=self.ds[0]
        changed={**d,'group':'different'};atomic_json(self.root/'datasets'/d['id']/'dataset.json',changed)
        with self.assertRaisesRegex(ValueError,'source changed'): campaign.request_start(self.root,r['id'])
        self.assertEqual(campaign.read(self.root,r['id'])['status'],'ready')

    def test_asr_config_independent_of_diarizer_and_raw_only_worker(self):
        d=self.ds[0];a=asr_key(d,campaign.PIPELINE,{'threads':2},{})
        self.assertEqual(a,asr_key(d,{**campaign.PIPELINE,'diarization_model':'3.1','expected_speakers':3}, {'threads':2},{}))
        for field,value in [('model','large-v3'),('glossary','new'),('transcription_backend','faster_whisper'),('language','it')]:
            self.assertNotEqual(a,asr_key(d,{**campaign.PIPELINE,field:value},{'threads':2},{}))
        from backend.lab_worker import diarize_origin
        origin=seal_snapshot(self.root/'origin',{'asr_segments':[segment()],'pipeline_metrics':{}},a)
        context=SimpleNamespace(UPLOAD_DIR=self.root,jobs={},_set_job_control_defaults=lambda j:None,
            _prepare_diarization_audio=lambda *_:'fixture.wav')
        def diarize(id,_audio,segs,*_args):
            self.assertIsNone(segs[0]['speaker']);context.jobs[id]['turns']={'standard':[[0,1,'x']],'exclusive':None}
            return [segment('Speaker 1')]
        context._run_diarization_worker=MagicMock(side_effect=diarize)
        with patch('backend.runner.run_file') as asr:
            result=diarize_origin({'asr_origin':str(origin),'asr_key':a},{**campaign.PIPELINE,'diarization_mode':'conservative','audio_path':'fixture.wav','hf_token':'fake'},self.root,context)
        asr.assert_not_called();self.assertTrue(result['metrics']['asr_reused']);self.assertFalse(context.jobs)

    def test_four_phases_defaults_frozen_before_evaluation_offline_optional(self):
        r=campaign.prepare(self.root);campaign.request_start(self.root,r['id']);calls=[]
        def fake_run(id,_ctx,external_job=None,external_deadline=None):
            run=lab.read_record(id);calls.append(copy.deepcopy(run));run.update(status='done',results=[])
            atomic_json(lab.path_for(id)/'record.json',run)
        fake_advice={'status':'done','model':'fake','seconds':0}
        with patch.object(lab,'execute_run',side_effect=fake_run),patch('backend.lab_advisor.consult',return_value=fake_advice),\
             patch('backend.lab_models.diarizer31_available',return_value=False),patch.object(campaign,'offline_sweep',return_value=None),\
             patch.object(campaign,'permutation_check'):
            campaign.execute(self.root,r['id'],self.ctx)
        result=campaign.read(self.root,r['id'])
        self.assertEqual(result['status'],'done');self.assertEqual([c['campaign_phase'] for c in calls],[1,2,3])
        self.assertEqual(result['locked']['parameters'],{'context_turns':2,'semantic_confidence':.9})
        self.assertEqual([a['checkpoint'] for a in result['advisor']],['protocol','calibration','final'])
        self.assertTrue(any(p['number']==4 and p['status']=='unavailable' for p in result['phases']))
        self.assertFalse(self.ctx.jobs)

    def test_global_budget_includes_advice_and_cleanup(self):
        r=campaign.prepare(self.root);r['budget_seconds']=1;campaign.save(self.root,r);campaign.request_start(self.root,r['id'])
        clock=[0.]
        def advice(*args,**kw): clock[0]=2.;return {'status':'done','model':'fake','seconds':2}
        with patch.object(campaign.time,'monotonic',side_effect=lambda:clock[0]),patch('backend.lab_advisor.consult',side_effect=advice),patch.object(lab,'execute_run') as run:
            campaign.execute(self.root,r['id'],self.ctx)
        run.assert_not_called();result=campaign.read(self.root,r['id'])
        self.assertEqual(result['status'],'partial');self.assertEqual(result['elapsed_seconds'],2);self.assertFalse(self.ctx.jobs)

    def test_pairs_ignore_missing_variants_and_unavailable_gold_default(self):
        rows=[{'dataset_id':'a','variant':v,'status':'done'} for v in campaign.VARIANTS]
        rows+=[{'dataset_id':'b','variant':'baseline','status':'done'}]
        selected,ids=campaign.paired(rows);self.assertEqual(ids,['a']);self.assertEqual(len(selected),4)
        self.assertFalse(campaign.assessment([], 'laya_temporal')['promising'])
        repeated=[{'dataset_id':'a','variant':v,'status':'done','repetition':1} for v in ('baseline','acoustic_laya')]
        repeated.append({'dataset_id':'a','variant':'baseline','status':'done','repetition':2})
        selected,_=campaign.paired(repeated,['baseline','acoustic_laya']);self.assertEqual(len(selected),2)

    def test_assessment_quality_guardrails_and_unavailable_control(self):
        rows=scored_rows(self.ds[:2])
        self.assertTrue(campaign.assessment(rows,'laya_temporal')['promising'])
        for row in rows:
            if row['variant']=='baseline': row['word_control']['metrics'].update(wder=0.,speaker_word_errors=0)
        self.assertIn('word_control_explains_gain',campaign.assessment(rows,'laya_temporal')['reasons'])
        rows[0]['word_control']['status']='unavailable'
        self.assertIn('word_control_unavailable',campaign.assessment(rows,'laya_temporal')['reasons'])
        rows=scored_rows(self.ds[:2])
        for row in rows:
            if row['variant']=='laya_temporal': row['diagnostics']['counts']['correct_changed_words']=1
        self.assertIn('correction_precision',campaign.assessment(rows,'laya_temporal')['reasons'])

    def test_calibration_finalist_not_reselected_on_evaluation(self):
        r=campaign.prepare(self.root);campaign.request_start(self.root,r['id']);calls=[]
        def run(id,ctx,**kw):
            rec=lab.read_record(id);calls.append(copy.deepcopy(rec))
            rows=scored_rows(rec['datasets'],rec['campaign_phase']==3)
            rec.update(status='done',results=[row for row in rows if row['variant'] in rec['variants']])
            atomic_json(lab.path_for(id)/'record.json',rec)
        def sweep(root,record,params,*args):
            rows=scored_rows([d for d in record['datasets'] if d['split']=='calibration'])
            return {'parameters':params,'paired_ids':campaign.paired(rows)[1],
                    'assessment':[campaign.assessment(rows,v) for v in ('laya_temporal','acoustic_laya')]}
        with patch.object(lab,'execute_run',side_effect=run),patch('backend.lab_advisor.consult',return_value={'status':'done','model':'fake','seconds':0}),\
             patch('backend.lab_models.diarizer31_available',return_value=False),patch.object(campaign,'offline_sweep',side_effect=sweep),patch.object(campaign,'permutation_check'):
            campaign.execute(self.root,r['id'],self.ctx)
        result=campaign.read(self.root,r['id']);self.assertEqual(result['status'],'done',result.get('error'))
        self.assertEqual(result['locked']['finalist'],'laya_temporal')
        complete=next(rec for rec in calls if rec['campaign_phase']==4)
        self.assertEqual(complete['variants'],['baseline','laya_temporal']);self.assertEqual(complete['mode'],'complete')
        self.assertEqual(complete['repetitions'],3)

    def test_prelaunch_budget_does_not_create_process(self):
        with patch.object(lab.subprocess,'Popen') as spawn:
            with self.assertRaises(TimeoutError): lab.supervise({'deadline':0},self.root,self.ctx,{'id':'fixture'})
        spawn.assert_not_called()

    def test_permutations_use_semantic_interpreter_without_application_imports(self):
        directory=self.root/'permutation-launch';directory.mkdir()
        atomic_json(directory/'result.json',{'status':'done','rows':[],'performance':{'peak_ram_bytes':1}})
        process=MagicMock();process.pid=999999;process.poll.return_value=0;process.returncode=0
        ctx=SimpleNamespace(load_config=lambda:{},job_processes={})
        with patch.object(lab.subprocess,'Popen',return_value=process) as spawn,patch('backend.lab_models.semantic_python',return_value='/fixture/semantic/python'):
            lab.supervise({'operation':'permutations'},directory,ctx,{'id':'fixture'})
        self.assertEqual(spawn.call_args.args[0][:3],['/fixture/semantic/python','-m','backend.lab_permutation'])
        self.assertFalse(ctx.job_processes)

    def test_bounded_json_preserves_previous_on_disk_limit(self):
        from backend.lab_storage import atomic_json as bounded
        p=self.root/'result.json';atomic_json(p,{'old':True})
        with patch('backend.lab_download.DiskBudget.reserve',side_effect=ValueError('budget')):
            with self.assertRaisesRegex(ValueError,'budget'): bounded(p,{'new':True},self.root)
        self.assertEqual(json.loads(p.read_text()),{'old':True});self.assertFalse(list(self.root.glob('*.tmp')))

    def test_api_prepare_read_export_and_explicit_start(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        app=FastAPI();lab.register_lab_routes(app,self.ctx);client=TestClient(app)
        with patch.object(campaign,'execute') as execute,patch('backend.lab_readiness.check',return_value={'ready':True}):
            self.assertEqual(client.get('/api/lab/campaigns').json(),[])
            response=client.post('/api/lab/campaigns',json={'name':campaign.NAME})
            self.assertEqual(response.status_code,200,response.text);id=response.json()['id']
            self.assertEqual(response.json()['status'],'ready')
            self.assertEqual(client.get('/api/lab/campaigns/'+id).json()['status'],'ready')
            self.assertEqual(client.get('/api/lab/campaigns/'+id+'/export?format=csv').status_code,200)
            execute.assert_not_called()
            self.assertEqual(client.post('/api/lab/campaigns/'+id+'/start').status_code,200)
            execute.assert_called_once()
            self.assertEqual(client.post('/api/lab/campaigns/'+id+'/start').status_code,409)
            self.assertTrue(client.post('/api/lab/campaigns/'+id+'/cancel').json()['cancel_requested'])

    def test_progress_legacy_live_and_terminal_preserves_cancellation(self):
        r=campaign.prepare(self.root)
        self.assertEqual(campaign.read(self.root,r['id'])['progress']['budget_remaining_seconds'],7200)
        campaign.request_start(self.root,r['id']);campaign.cancel(self.root,r['id'])
        campaign.update_progress(self.root,r['id'],phase=1,clip='fixture',variant='acoustic',worker_status='running',cases_completed=2,paired_clips=0)
        self.assertTrue(campaign.read(self.root,r['id'])['cancel_requested'])
        r=campaign.read(self.root,r['id']);r.update(status='partial',elapsed_seconds=12.5);campaign.save(self.root,r)
        progress=campaign.read(self.root,r['id'])['progress']
        self.assertEqual(progress['worker_status'],'idle');self.assertEqual(progress['budget_remaining_seconds'],7187.5)
        self.assertEqual(progress['cases_completed'],2)

    def test_comparison_view_excludes_incomplete_clip_and_repetition(self):
        rows=scored_rows(self.ds[:2]);rows.pop()
        for row in rows: row.update(language='en',scenario='fixture',split='calibration',original=True)
        view=lab.comparison_view({'variants':campaign.VARIANTS,'results':rows})
        self.assertEqual(view['paired_ids'],[self.ds[0]['id']]);self.assertEqual(view['paired_slots'],1)
        self.assertEqual(len(view['results']),4)
        self.assertTrue(all(a['aligned_correct_words']==100 for a in view['aggregates']))

    def test_readiness_offline_and_missing_asset_blocks_start(self):
        from backend import lab_readiness
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        r=campaign.prepare(self.root);binary=self.root/'cli';binary.write_bytes(b'fixture');binary.chmod(0o700)
        model=self.root/'model';model.write_bytes(b'fixture')
        ctx=SimpleNamespace(**vars(self.ctx));ctx._whisper_cpp_model_path=lambda _:model;ctx._whisper_cpp_binary=lambda:binary
        ctx.load_config=lambda:{'hf_token':'fixture'}
        with patch.object(lab_readiness,'availability',return_value={'available':True}),patch.object(lab_readiness,'community_available',return_value=True),\
             patch.object(lab_readiness,'diarizer31_available',return_value=False),patch.object(lab_readiness.importlib.metadata,'version',return_value='4.0'),\
             patch.object(lab_readiness.shutil,'which',return_value='fixture'):
            ready=lab_readiness.check(self.root,r['id'],ctx)
        self.assertTrue(ready['ready']);self.assertFalse(ready['models_loaded']);self.assertFalse(ready['downloads'])
        app=FastAPI();lab.register_lab_routes(app,self.ctx);client=TestClient(app)
        with patch.object(lab_readiness,'check',return_value={'ready':False,'errors':['Laya missing']}),patch.object(campaign,'execute') as execute:
            self.assertEqual(client.post('/api/lab/campaigns/'+r['id']+'/start').status_code,409)
        execute.assert_not_called();self.assertEqual(campaign.read(self.root,r['id'])['status'],'ready')

    def test_advisor_receives_only_generic_protocol(self):
        for prompt in campaign.ADVISOR_PROMPTS.values():
            self.assertNotIn('dataset_id',prompt);self.assertNotIn('ES200',prompt);self.assertNotIn('hf_',prompt)
            self.assertNotIn(str(self.root),prompt);self.assertIn('generale',prompt)

    def test_offline_31_requires_pipeline_and_both_weights(self):
        from backend.lab_models import diarizer31_available
        cfg=self.root/'config.yaml'; cfg.write_text('pipeline:\n  params:\n    segmentation: segmentation-repo\n    embedding: embedding-repo\n')
        weight=self.root/'pytorch_model.bin';weight.write_bytes(b'fixture')
        def cached(repo,file):
            if repo=='pyannote/speaker-diarization-3.1':return str(cfg)
            return str(weight)
        with patch('huggingface_hub.try_to_load_from_cache',side_effect=cached): self.assertTrue(diarizer31_available())
        with patch('huggingface_hub.try_to_load_from_cache',side_effect=lambda repo,file:str(cfg) if repo=='pyannote/speaker-diarization-3.1' else None): self.assertFalse(diarizer31_available())


if __name__=='__main__': unittest.main()
