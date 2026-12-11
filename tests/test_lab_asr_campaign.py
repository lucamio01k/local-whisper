"""Paired ASR, native timing and shared-model isolation contracts; fake inference."""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,MagicMock

os.environ['LOCAL_WHISPER_LAB_WORKER']='1'
from backend import lab,lab_campaign,lab_asr_campaign as campaign
from backend.lab_asr_worker import timestamp_diagnostics,prepare_asr
from backend.lab_suite import seal_snapshot,asr_key
from backend.storage import atomic_json,digest_file
from tests.test_lab_campaign import fixture_suite,segment


def detail(words='hello',speaker='Speaker 1',valid=True):
    source=[segment(speaker,text=words)]
    if not valid: source[0]['words'][0]['end']=source[0]['words'][0]['start']
    metrics={'wer':0.,'wder':0.,'der':0.,'pyannote_der':0.,'reference_words':1,'word_errors':0,
        'aligned_correct_words':1,'speaker_word_errors':0,'audio_seconds':55.5,'gold_seconds':1.,
        'der_detail_seconds':{'total':1.,'confusion':0.,'missed detection':0.,'false alarm':0.}}
    return {'status':'done','segments':source,'baseline_segments':copy.deepcopy(source),'asr_segments':copy.deepcopy(source),
        'metrics':metrics,'baseline_speaker_mapping':{'Speaker 1':'gold','Speaker 2':'other'},
        'word_control':{'status':'done' if valid else 'unavailable','metrics':metrics if valid else None,'segments':source if valid else None},
        'timestamp_diagnostics':timestamp_diagnostics(source,55.5),'diagnostics':{'counts':{}},'decisions':[],'warnings':[],
        'performance':{'total_seconds':1.,'refiner_seconds':0.,'peak_ram_bytes':100},'turns':{'standard':[[0,1,'x']],'exclusive':None}}


class TimingContracts(unittest.TestCase):
    def test_lexical_point_anchors_and_hyphen_conversion_preserve_native_data(self):
        from backend.lab_metrics import lexical_hypothesis,evaluate
        seg=segment(start=0.,text='hello user-friendly',words=[{'word':'hello','start':.3,'end':.3},
            {'word':'userfriendly','start':.4,'end':.8}])
        seg['end']=1.
        before=copy.deepcopy(seg)
        hyp=lexical_hypothesis([seg],[[.1,.9]],1.)
        self.assertEqual([t for t,_ in hyp],['hello','user','friendly'])
        gold={'verified':True,'uem':[[.1,.9]],'text':'hello user-friendly','words':[
            {'word':'hello','start':.2,'end':.3,'speaker':'gold'},
            {'word':'user-friendly','start':.4,'end':.8,'speaker':'gold'}]}
        self.assertEqual(evaluate(gold,[seg],1.)['wer'],0.)
        self.assertEqual(seg,before)
        self.assertFalse(timestamp_diagnostics([seg],1.)['control_eligible'])
        seg['words'][0]['start']=None
        self.assertIsNone(lexical_hypothesis([seg],[[.1,.9]],1.))
        scores=evaluate(gold,[seg],1.)
        self.assertIsNone(scores['wer']);self.assertIn('lexical metrics unavailable',scores['warnings'][0])
        seg['words'][0]['start']=.3;seg['text']='hello different'
        self.assertIsNone(lexical_hypothesis([seg],[[.1,.9]],1.))

    def test_native_times_no_repair_invalid_order_bounds_mismatch(self):
        segs=[segment(text='hello bye',words=[{'word':'hello','start':.1,'end':.8},{'word':'bye','start':.6,'end':1.2}])]
        before=copy.deepcopy(segs);r=timestamp_diagnostics(segs,1.)
        self.assertFalse(r['control_eligible']);self.assertIn('order_or_overlap',r['counts']);self.assertIn('outside_clip',r['counts'])
        self.assertEqual(segs,before);self.assertFalse(r['transformations'])
        segs[0]['words'][0].update(start=None,end=None)
        self.assertIn('invalid_interval',timestamp_diagnostics(segs,1)['counts'])
        segs[0]['text']='different'
        self.assertIn('text_word_mismatch',timestamp_diagnostics(segs,1)['counts'])
        self.assertTrue(timestamp_diagnostics([segment()],1)['control_eligible'])
        self.assertFalse(timestamp_diagnostics([segment(words=[])],1)['control_eligible'])

    def test_qwen_chunk_offsets_not_applied_twice(self):
        seg=segment(start=30.,text='hello')
        before=copy.deepcopy(seg)
        self.assertTrue(timestamp_diagnostics([seg],55.5)['control_eligible'])
        self.assertEqual(seg,before)
        seg['words'][0]['start']=60.1
        self.assertFalse(timestamp_diagnostics([seg],55.5)['control_eligible'])

    def test_same_shared_turns_no_pyannote_and_gold_not_forwarded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);audio=root/'audio.wav';audio.write_bytes(b'fixture')
            turns={'standard':[[0,1,'x']],'exclusive':None}
            path=seal_snapshot(root/'turns',{'audio_sha256':digest_file(audio),'turns':turns,'performance':{'total_seconds':2.,'peak_ram_bytes':100}},'t')
            ctx=SimpleNamespace(_audio_duration=lambda _:1)
            spec={'shared_turns':{'path':str(path),'key':'t'},'parameters':{}}
            request={'audio_path':str(audio),'model':'qwen3-asr-1.7b','transcription_backend':'qwen3_asr','diarization_precision':'segments'}
            with patch('backend.runner.run_file',return_value={'raw_segments':[segment()],'metrics':{}}) as run,patch('backend.engine.infer_turns') as infer:
                r=prepare_asr(spec,request,root,ctx)
            self.assertFalse(run.call_args.args[0]['diarize']);self.assertEqual(run.call_args.args[0]['diarization_precision'],'words')
            self.assertNotIn('reference',run.call_args.args[0]);infer.assert_not_called()
            self.assertEqual(r['turns'],turns);self.assertEqual(r['segments'][0]['speaker'],'Speaker 1')
            self.assertIsNone(r['raw_segments'][0]['speaker'])
            with patch('backend.runner.run_file') as run:
                origin=seal_snapshot(root/'origin',{'asr_segments':[segment()],'pipeline_metrics':{},'original_asr_seconds':3.},'a')
                reused=prepare_asr({**spec,'asr_origin':str(origin),'asr_key':'a'},request,root,ctx)
            run.assert_not_called();self.assertEqual(reused['original_asr_seconds'],3.)


class CommonDenominatorContracts(unittest.TestCase):
    def test_common_subset_is_identical_missing_control_absent(self):
        values={'a':{0:{'expected':'g','predicted':'g'},1:{'expected':'g','predicted':'x'}},
                'b':{1:{'expected':'g','predicted':'g'},2:{'expected':'g','predicted':'g'}},
                'a:word_control':None,'b:word_control':None}
        r=campaign.common_score({'clip':values},['a','b'],3)
        self.assertEqual(r['words'],1);self.assertEqual(r['coverage'],1/3)
        self.assertEqual(r['scores']['a']['wder'],1);self.assertEqual(r['scores']['b']['wder'],0)
        self.assertIsNone(r['word_control_scores']['a']['wder'])
        values['a:word_control']={1:{'expected':'g','predicted':'g'}};values['b:word_control']=values['b']
        r=campaign.common_score({'clip':values},['a','b'],3)
        self.assertEqual(r['word_control_scores']['a']['words'],r['word_control_baseline_scores']['a']['words'])
        self.assertEqual(r['word_control_baseline_scores']['a']['wder'],1.)

    def test_gold_mismatch_unknown_and_partial_uem(self):
        gold={'verified':True,'text':'hello bye','uem':[[0,1]],'words':[{'word':'hello','start':.1,'end':.8,'speaker':'gold'},
              {'word':'bye','start':2.,'end':3.,'speaker':'gold'}]}
        d=detail();r=campaign.lexical_labels(gold,d)
        self.assertEqual(set(r),{0})
        gold['text']='different';self.assertIsNone(campaign.lexical_labels(gold,d))
        gold['text']='hello bye';gold['words'][0]['speaker']=None
        self.assertEqual(campaign.lexical_labels(gold,d),{})

    def test_origin_invalidates_backend_aligner_weights_chunking(self):
        ds={'audio_sha256':'a'};pipe={'model':'qwen3-asr-1.7b','transcription_backend':'qwen3_asr'}
        key=asr_key(ds,pipe,{'threads':2},{'asr_identity':{'aligner':'a','chunk_seconds':30}})
        for identity in ({'aligner':'b','chunk_seconds':30},{'aligner':'a','chunk_seconds':15}):
            self.assertNotEqual(key,asr_key(ds,pipe,{'threads':2},{'asr_identity':identity}))


class CampaignContracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.ds=fixture_suite(self.root)
        self.patch=patch.object(lab,'LAB_DIR',self.root);self.patch.start()
        self.ctx=SimpleNamespace(jobs={},heavy_job=lambda f:f,load_config=lambda:{},WHISPER_MODELS={'large-v3-turbo','large-v3'},
            PERFORMANCE_PROFILES={'balanced'},DIARIZATION_DEVICES={'auto'})
        self.calls=[]
    def tearDown(self): self.patch.stop();self.temp.cleanup()
    def fake_run(self,id,ctx,**kw):
        rec=lab.read_record(id);self.calls.append(copy.deepcopy(rec));rows=[]
        for ds in rec['datasets']:
            case=ds['id']+'-0-baseline';value=detail()
            error={'turbo':1,'v3':0,'qwen':1}[rec['asr_id']]
            if ds['split']=='evaluation': error={'turbo':0,'v3':1,'qwen':0}[rec['asr_id']]
            value['metrics'].update(wer=float(error),word_errors=error)
            atomic_json(lab.path_for(id)/case/'result.json',value)
            rows.append({'dataset_id':ds['id'],'case_key':case,'variant':'baseline','status':'done','metrics':value['metrics'],
                'timestamp_diagnostics':value['timestamp_diagnostics'],'word_control':value['word_control'],
                'performance':value['performance'],'diagnostics':value['diagnostics'],'language':'en','scenario':'fixture','split':ds['split'],'original':True})
        rec.update(status='done',results=rows);atomic_json(lab.path_for(id)/'record.json',rec)
    def fake_turns(self,spec,*_args):
        return {'status':'done','audio_sha256':spec['audio_sha256'],'turns':{'standard':[[0,1,'x']],'exclusive':None},
                'performance':{'total_seconds':1.,'peak_ram_bytes':10}}
    def assets(self): return {c['id']:{'available':True} for c in campaign.CONFIGS}
    def test_prepare_no_execution_and_legacy_campaign_unchanged(self):
        with patch.object(lab,'execute_run') as run,patch.object(campaign,'asr_assets') as assets:
            r=lab_campaign.prepare(self.root,campaign.NAME)
        run.assert_not_called();assets.assert_not_called();self.assertEqual(r['status'],'ready')
        self.assertEqual(len(r['asr_configurations']),3);self.assertIn('already examined',r['selection_note'])
        self.assertEqual(json.loads(lab_campaign.export(self.root,r['id']))['asr_comparison']['evaluation']['paired_ids'],[])

    def test_four_phases_shared_once_frozen_choice_and_gold_isolation(self):
        r=lab_campaign.prepare(self.root,campaign.NAME);lab_campaign.request_start(self.root,r['id'])
        with patch.object(campaign,'asr_assets',return_value=self.assets()),patch.object(lab,'supervise',side_effect=self.fake_turns) as shared,\
             patch.object(lab,'execute_run',side_effect=self.fake_run),patch('backend.lab_advisor.consult',return_value={'status':'done','model':'fake','seconds':0}),\
             patch.object(lab_campaign,'update_progress',wraps=lab_campaign.update_progress) as progress:
            lab_campaign.execute(self.root,r['id'],self.ctx)
        result=lab_campaign.read(self.root,r['id']);self.assertEqual(result['status'],'done',result.get('error'))
        self.assertEqual(shared.call_count,12)
        self.assertTrue(all('reference' not in call.args[0] for call in shared.call_args_list))
        self.assertEqual(result['locked']['asr_id'],'v3')  # Evaluation favors turbo but never reselects.
        self.assertEqual([c['campaign_phase'] for c in self.calls],[1,1,2,3,3,3,4])
        self.assertEqual(self.calls[-1]['variants'],lab_campaign.VARIANTS)
        keys=[c['shared_turns'][self.ds[0]['id']]['key'] for c in self.calls[:3]]
        self.assertEqual(len(set(keys)),1);self.assertFalse(self.ctx.jobs)
        self.assertEqual(result['asr_comparison']['evaluation']['common']['words'],6)
        self.assertIn('word_control_json',lab_campaign.export(self.root,r['id'],'csv'))
        resets=[call.kwargs for call in progress.call_args_list if call.kwargs.get('worker_status')=='idle' and call.kwargs.get('run_id','unset') is None and 'phase' in call.kwargs]
        self.assertEqual(len(resets),4)
        self.assertTrue(all(c['cases_completed']==0 and c['cases_total'] is None and c['paired_clips']==0 for c in resets))

    def test_optional_qwen_skip_and_timestamp_audit_no_laya(self):
        r=lab_campaign.prepare(self.root,campaign.NAME);lab_campaign.request_start(self.root,r['id'])
        assets=self.assets();assets['qwen']={'available':False,'reason':'offline absent'}
        original=self.fake_run
        def run(id,ctx,**kw):
            original(id,ctx,**kw);rec=lab.read_record(id)
            if rec['campaign_phase']==3:
                rec['results'][0]['word_control']={'status':'unavailable','metrics':None};atomic_json(lab.path_for(id)/'record.json',rec)
        with patch.object(campaign,'asr_assets',return_value=assets),patch.object(lab,'supervise',side_effect=self.fake_turns),\
             patch.object(lab,'execute_run',side_effect=run),patch('backend.lab_advisor.consult',return_value={'status':'unavailable','model':'fake','seconds':0}):
            lab_campaign.execute(self.root,r['id'],self.ctx)
        result=lab_campaign.read(self.root,r['id'])
        self.assertEqual(result['status'],'done');self.assertEqual(result['asr_audit']['status'],'unavailable')
        self.assertNotIn(4,[c['campaign_phase'] for c in self.calls]);self.assertNotIn('qwen',[c['asr_id'] for c in self.calls])

    def test_canceled_before_start_does_not_launch(self):
        r=lab_campaign.prepare(self.root,campaign.NAME);lab_campaign.request_start(self.root,r['id']);lab_campaign.cancel(self.root,r['id'])
        with patch.object(campaign,'asr_assets',return_value=self.assets()),patch.object(lab,'supervise') as run,patch('backend.lab_advisor.consult') as consult:
            lab_campaign.execute(self.root,r['id'],self.ctx)
        run.assert_not_called();consult.assert_not_called();self.assertFalse(self.ctx.jobs)
        self.assertEqual(lab_campaign.read(self.root,r['id'])['status'],'canceled')

    def test_qwen_requires_all_indexed_shards_without_loading_models(self):
        folders=[]
        for repo in ('asr','aligner'):
            folder=self.root/repo;folder.mkdir();folders.append(folder)
            for name in ('config.json','preprocessor_config.json','tokenizer_config.json','vocab.json','merges.txt','model-1.safetensors'):
                (folder/name).write_bytes(b'fixture')
        atomic_json(folders[0]/'model.safetensors.index.json',{'weight_map':{'a':'model-1.safetensors','b':'model-2.safetensors'}})
        runtime=self.root/'.venv-qwen/bin/python';runtime.parent.mkdir(parents=True);runtime.write_bytes(b'fixture')
        ctx=SimpleNamespace(BASE_DIR=self.root,QWEN_REPOS=['asr','aligner'],_qwen_snapshot=lambda repo:self.root/repo)
        with patch.object(campaign.subprocess,'run') as run:
            result=campaign.qwen_assets(ctx)
        self.assertFalse(result['available']);run.assert_not_called()

    def test_pipeline_model_backend_validation(self):
        p=lab.pipeline_config({'pipeline':{'model':'qwen3-asr-1.7b','transcription_backend':'qwen3_asr'}},self.ctx)
        self.assertEqual(p['model'],'qwen3-asr-1.7b')
        for model,backend in [('large-v3','qwen3_asr'),('qwen3-asr-1.7b','whisper_cpp')]:
            with self.assertRaises(ValueError): lab.pipeline_config({'pipeline':{'model':model,'transcription_backend':backend}},self.ctx)

    def test_partial_comparison_never_uses_unpaired_clips(self):
        r=lab_campaign.prepare(self.root,campaign.NAME);r['asr_availability']=self.assets()
        r['asr_availability']['qwen']['available']=False
        for c in campaign.CONFIGS[:2]:
            rec=lab.prepare_run({'dataset_ids':[d['id'] for d in self.ds[:2]],'variants':['baseline'],'pipeline':{**lab_campaign.PIPELINE,**{k:v for k,v in c.items() if k!='id'}}},self.ctx)
            rec['asr_id']=c['id'];rec['campaign_phase']=1;atomic_json(lab.path_for(rec['id'])/'record.json',rec)
            self.fake_run(rec['id'],self.ctx)
            r['phases'].append({'number':1,'run_id':rec['id'],'split':'calibration','asr_id':c['id'],'status':'done'})
        rec=lab.read_record(r['phases'][-1]['run_id']);rec['results'].pop();rec['status']='partial';atomic_json(lab.path_for(rec['id'])/'record.json',rec)
        view=campaign.comparison(self.root,r)['calibration']
        self.assertEqual(view['paired_ids'],[rec['results'][0]['dataset_id']])
        self.assertTrue(all(s['clips']==1 for s in view['aggregates'] if s['channel']=='all'))
        self.assertIsNone(campaign.choose_candidate(self.root,r)['asr_id'])

    def test_global_deadline_includes_consult_and_no_workers_spawned(self):
        r=lab_campaign.prepare(self.root,campaign.NAME);r['budget_seconds']=1;lab_campaign.save(self.root,r);lab_campaign.request_start(self.root,r['id'])
        clock=[0.]
        def consult(*args,**kwargs): clock[0]=2.;return {'status':'timeout','model':'fake','seconds':2.}
        with patch.object(campaign,'asr_assets',return_value=self.assets()),patch.object(campaign.time,'monotonic',side_effect=lambda:clock[0]),\
             patch('backend.lab_advisor.consult',side_effect=consult),patch.object(lab,'supervise') as spawn:
            lab_campaign.execute(self.root,r['id'],self.ctx)
        spawn.assert_not_called();self.assertFalse(self.ctx.jobs)
        result=lab_campaign.read(self.root,r['id']);self.assertEqual(result['status'],'partial');self.assertEqual(result['elapsed_seconds'],2.)

    def test_api_prepare_and_read_do_not_launch_models(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        app=FastAPI();lab.register_lab_routes(app,self.ctx);client=TestClient(app)
        with patch.object(campaign,'execute') as run,patch.object(campaign,'asr_assets') as assets:
            response=client.post('/api/lab/campaigns',json={'name':campaign.NAME})
            self.assertEqual(response.status_code,200,response.text);id=response.json()['id']
            self.assertEqual(client.get('/api/lab/campaigns/'+id).json()['status'],'ready')
            self.assertEqual(client.get('/api/lab/campaigns/'+id+'/export?format=csv').status_code,200)
        run.assert_not_called();assets.assert_not_called()

    def test_budget_supervisor_terminates_own_worker_on_timeout(self):
        folder=self.root/'supervised';folder.mkdir()
        process=MagicMock();process.pid=99999;process.poll.return_value=None
        ctx=SimpleNamespace(job_processes={},load_config=lambda:{},_terminate_process=MagicMock())
        with patch.object(lab.subprocess,'Popen',return_value=process),patch.object(lab,'sample_tree',return_value=(0,{99999})),\
             patch.object(lab.time,'monotonic',side_effect=[0.,0.,2.]),patch.object(lab.time,'sleep'):
            with self.assertRaises(TimeoutError): lab.supervise({'deadline':1.},folder,ctx,{'id':'fixture'})
        ctx._terminate_process.assert_called_once_with(process);process.wait.assert_called();self.assertFalse(ctx.job_processes)


if __name__=='__main__': unittest.main()
