"""Official native adapter and paired diarizer campaign; no real inference."""
import copy
import io
import json
import os
import tarfile
import tempfile
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,MagicMock

os.environ['LOCAL_WHISPER_LAB_WORKER']='1'
from backend import lab,lab_campaign,lab_diarization as campaign,nemotron,nemotron_assets
from backend.diarizers import validate
from backend.lab_suite import seal_snapshot
from backend.lab_download import DiskBudget
from backend.storage import atomic_json,digest_file
from tests.test_lab_campaign import fixture_suite,segment


class NativeContracts(unittest.TestCase):
    def setUp(self):
        self.monitor=patch('backend.nemotron.MemoryWatch.require_monitor');self.monitor.start()
    def tearDown(self):self.monitor.stop()
    def test_counts_devices_and_overlap(self):
        for params in [(2,None,None),(None,1,None),(None,None,8)]:
            with self.assertRaises(ValueError):validate('nemotron-3',*params)
        validate('community-1',4);validate('nemotron-3')
        d={'features':{'backend_metal':True},'accelerator_available':True}
        self.assertEqual(nemotron.resolve_device('auto',d),'metal')
        self.assertEqual(nemotron.resolve_device('cpu',d),'cpu')
        with self.assertRaises(RuntimeError):nemotron.resolve_device('mps',{})
        turns=nemotron.parse_segments({'segments':[{'start':0,'end':1,'speaker':1},{'start':.5,'end':1.5,'speaker':8}]},2)
        self.assertEqual(len(turns),2);self.assertEqual(turns[1][2],'nemotron_8')
        self.assertEqual(nemotron.parse_segments({'segments':[]},1),[])
        for s in [{'start':0,'end':0,'speaker':1},{'start':0,'end':2,'speaker':1},{'start':0,'end':1,'speaker':9}]:
            with self.assertRaises(ValueError):nemotron.parse_segments({'segments':[s]},1)

    def test_thread_constraint_prevents_launch_before_any_audio_or_model(self):
        with patch('backend.nemotron.availability',return_value={'available':True}),patch.dict(os.environ,{'LOCAL_WHISPER_NEMOTRON_CPU_THREADS':'2'}),patch('backend.nemotron.subprocess.Popen') as spawn:
            with self.assertRaisesRegex(RuntimeError,'4 thread'):nemotron.infer('never.wav')
        spawn.assert_not_called()

    def test_native_paths_stateful_preset_and_missing_cost_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'audio.wav'
            with wave.open(str(p),'wb') as f:f.setparams((1,2,16000,0,'NONE',''));f.writeframes(b'\0'*32000)
            commands=[]
            def fake(command,**kw):
                commands.append(command);output=Path(command[command.index('--output')+1]);atomic_json(output,{'segments':[{'start':0,'end':1,'speaker':1}]})
                return SimpleNamespace(returncode=0,poll=lambda:0)
            with patch('backend.nemotron.availability',return_value={'available':True,'binary':'/official/bin/nemo-speech','model_path':'/local/model.gguf','model':'nemotron'}),\
                 patch('backend.nemotron.subprocess.Popen',side_effect=fake),patch.dict(os.environ,{'LOCAL_WHISPER_NEMOTRON_CPU_THREADS':'4'}):
                r=nemotron.infer(p,'cpu')
            self.assertIn('v3-offline',commands[0]);self.assertNotIn('--offline',commands[0]);self.assertIn('/local/model.gguf',commands[0])
            self.assertIsNone(r['exclusive']);self.assertIsNone(r['load_seconds']);self.assertEqual(r['cpu_threads_native'],4)

    def test_cache_model_and_preset_identity_no_pyannote_load(self):
        from backend.engine import cache_signature,infer_turns
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/'audio';a.write_bytes(b'fixture')
            with patch('backend.nemotron_assets.availability',return_value={'revision':'a'}):first=cache_signature(a,'nemotron-3','metal')[0]
            with patch('backend.nemotron_assets.availability',return_value={'revision':'b'}):second=cache_signature(a,'nemotron-3','metal')[0]
            self.assertNotEqual(first,second)
        with patch('backend.nemotron.infer',return_value={'standard':[]}) as native:
            self.assertEqual(infer_turns('file',[],'',diarization_model='nemotron-3'),{'standard':[]})
        native.assert_called_once()
        with self.assertRaisesRegex(ValueError,'Acoustic refiner'):infer_turns('file',[],'',diarization_model='nemotron-3',lab_refinement={'a':1})

    def test_bounded_safe_archive_and_incomplete_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);archive=root/'bad.tar'
            with tarfile.open(archive,'w') as t:
                info=tarfile.TarInfo('../escaped');info.size=1;t.addfile(info,io.BytesIO(b'x'))
            with self.assertRaises(tarfile.FilterError):nemotron_assets.safe_extract(archive,root/'out',DiskBudget(root,100000))
            with patch.object(nemotron_assets,'HOME_DIR',root):self.assertFalse(nemotron_assets.availability(True)['available'])

    def test_footprint_and_deadline_terminate_native_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'audio.wav'
            with wave.open(str(p),'wb') as f:f.setparams((1,2,16000,0,'NONE',''));f.writeframes(b'\0'*32000)
            for memory,deadline,error in [(9*1024**3,None,RuntimeError),(1,time.monotonic()-1,TimeoutError)]:
                proc=MagicMock();proc.poll.return_value=None
                with patch('backend.nemotron.availability',return_value={'available':True,'binary':'/official/bin/nemo-speech','model_path':'/local/model.gguf'}),\
                     patch('backend.nemotron.subprocess.Popen',return_value=proc),patch('backend.diarization_resources.sample_tree',return_value={'rss_bytes':memory,'footprint_bytes':memory,'pids':[1],'complete':True}),\
                     patch.dict(os.environ,{'LOCAL_WHISPER_NEMOTRON_CPU_THREADS':'4'}):
                    with self.assertRaises(error):nemotron.infer(p,'cpu',deadline=deadline)
                proc.terminate.assert_called_once();proc.wait.assert_called_once()


class ScoringContracts(unittest.TestCase):
    def test_partial_word_assignment_preserves_native_data_and_same_denominator(self):
        source=[segment(text='hello unsure bye',end=3.,words=[{'word':'hello','start':.1,'end':.8},
            {'word':' unsure','start':1.,'end':1.},{'word':' bye','start':2.1,'end':2.8}])]
        gold={'verified':True,'text':'hello unsure bye','turns':[[0,2,'a'],[2,3,'b']],
              'words':[{'word':'hello','start':.1,'end':.8,'speaker':'a'}, {'word':'unsure','start':1.,'end':1.1,'speaker':'a'},
                       {'word':'bye','start':2.1,'end':2.8,'speaker':'b'}]}
        turns={'standard':[[0,2,'x'],[2,3,'y']],'exclusive':None};mapping={'Speaker 1':'a','Speaker 2':'b'};before=copy.deepcopy(source)
        base=campaign.assignment(gold,source,turns,3,'segments',mapping);word=campaign.assignment(gold,source,turns,3,'words',mapping)
        self.assertEqual(word['metrics']['wer'],base['metrics']['wer']);self.assertEqual(word['metrics']['wer'],0.)
        self.assertEqual(word['assignment_counts'],{'direct_timed_words':2,'inherited_words':1,'segment_fallback_words':0})
        self.assertEqual(len(word['timed_labels']),2);self.assertEqual(source,before)
        r=campaign.common_speaker([{**base,'case_key':'base'},{**word,'case_key':'word'}],'timed_labels')
        self.assertEqual(r['words'],2);self.assertEqual(r['scores']['base']['errors'],1);self.assertEqual(r['scores']['word']['errors'],0)
        source[0]['text']='hello different'
        fallback=campaign.assignment(gold,source,turns,3,'words',mapping)
        self.assertEqual(fallback['assignment_counts']['segment_fallback_words'],2)

    def test_native_gold_pause_sensitivity_and_speaker_permutations(self):
        g={'verified':True,'turns':[[0,3,'a']],'words':[{'word':'one','start':0,'end':1,'speaker':'a'},{'word':'two','start':2,'end':3,'speaker':'a'}]}
        raw=[[0,1,'x'],[2,3,'x']]
        a=campaign.native_score(g,raw,3,0,False);b=campaign.native_score(g,raw,3,0,True)
        self.assertGreater(a['der'],b['der']);self.assertEqual(b['der'],0.)
        self.assertEqual(b,campaign.native_score(g,[[0,1,'z'],[2,3,'z']],3,0,True))
        self.assertIsNone(campaign.native_score({},raw,3))

    def test_assignment_rejects_timestamp_mutation(self):
        source=[segment()];changed=copy.deepcopy(source)
        changed[0]['words'][0]['end']+=.01
        with patch.object(campaign,'assign_speakers',return_value=changed):
            with self.assertRaisesRegex(ValueError,'timestamp'):
                campaign.assignment({},source,{'standard':[]},1,'words',{})


class CampaignContracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.ds=fixture_suite(self.root)
        self.patch=patch.object(lab,'LAB_DIR',self.root);self.patch.start()
        self.monitor=patch.object(campaign,'preflight',return_value={'available':True});self.monitor.start()
        self.ctx=SimpleNamespace(jobs={},heavy_job=lambda f:f)
    def tearDown(self):self.monitor.stop();self.patch.stop();self.tmp.cleanup()
    def prepare(self):
        r=lab_campaign.prepare(self.root,campaign.NAME)
        for d in self.ds:
            for asr in ('turbo','qwen'):
                key=r['id']+d['id']+asr;p=seal_snapshot(self.root/'origins'/key,{'asr_segments':[segment()]},key)
                r['asr_sources'][d['id']+':'+asr]={'path':str(p),'key':key,'sha256':digest_file(p)}
        lab_campaign.save(self.root,r);return r
    def fake_turns(self,spec,folder,*args):
        self.assertNotIn('reference',spec);self.assertNotIn('asr_origin',spec)
        result={'status':'done','turns':{'standard':[[0,1,'raw-'+spec['diarizer']]],'exclusive':None,'device':'cpu','peak_ram_bytes':150,'peak_footprint_bytes':250},
            'performance':{'total_seconds':1.,'peak_ram_bytes':100,'peak_footprint_bytes':200,'refiner_seconds':0.}}
        atomic_json(folder/'result.json',result);return result
    def test_prepare_no_models_infer_or_start_and_resource_preflight(self):
        with patch.object(lab,'supervise') as spawn:
            r=lab_campaign.prepare(self.root,campaign.NAME)
        self.assertEqual(r['status'],'ready');self.assertEqual(r['budget_seconds'],1800);self.assertEqual(len(r['datasets']),12);spawn.assert_not_called()
        with patch('backend.nemotron_assets.availability',return_value={'available':True}),patch('backend.lab_readiness.community_available',return_value=True),patch.dict(os.environ,{'LOCAL_WHISPER_NEMOTRON_CPU_THREADS':'2'}):
            ready=campaign.readiness(self.root,r)
        self.assertFalse(ready['ready']);self.assertIn('4 thread',ready['errors'][0])

    def test_api_rejects_start_when_resource_incompatible_and_keeps_ready(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        r=lab_campaign.prepare(self.root,campaign.NAME)
        with patch('backend.nemotron_assets.availability',return_value={'available':True}),patch('backend.lab_readiness.community_available',return_value=True),\
             patch.dict(os.environ,{'LOCAL_WHISPER_NEMOTRON_CPU_THREADS':'2'}),patch.object(lab,'supervise') as spawn:
            app=FastAPI();lab.register_lab_routes(app,self.ctx)
            client=TestClient(app);response=client.post('/api/lab/campaigns/'+r['id']+'/start',json={})
        self.assertEqual(response.status_code,409);self.assertIn('4 thread',response.text);spawn.assert_not_called()
        self.assertEqual(lab_campaign.read(self.root,r['id'])['status'],'ready')
    def test_full_fake_campaign_origins_fixed_turns_and_exports(self):
        r=self.prepare();lab_campaign.request_start(self.root,r['id'])
        with patch.object(campaign,'readiness',return_value={'ready':True}),patch.object(lab,'supervise',side_effect=self.fake_turns) as infer,\
             patch('backend.lab_advisor.consult',return_value={'status':'done','model':'fake','seconds':0}):
            lab_campaign.execute(self.root,r['id'],self.ctx)
        result=lab_campaign.read(self.root,r['id']);self.assertEqual(result['status'],'done',result.get('error'))
        self.assertEqual(infer.call_count,25);self.assertEqual(len(result['assignment_results']),96)
        self.assertEqual(result['diarization_comparison']['paired_clips'],12);self.assertFalse(self.ctx.jobs)
        self.assertTrue(all(v['peak_footprint_bytes']==250 for v in result['diarization_comparison']['native']))
        self.assertEqual(result['turn_results'][0]['performance']['peak_footprint_bytes'],200)
        for row in result['assignment_results']:self.assertEqual(row['metrics']['wer'],0.)
        self.assertEqual(len(json.loads(lab_campaign.export(self.root,r['id']))['details']),96)
        self.assertEqual(len(json.loads(lab_campaign.export(self.root,r['id']))['native_details']),24)
        self.assertIn('native_metrics',lab_campaign.export(self.root,r['id'],'csv'))
        with self.assertRaises(ValueError):campaign.case(self.root,r['id'],'../secret')
    def test_cancellation_and_global_timeout_preserve_completions(self):
        for cancel in (True,False):
            r=self.prepare();r['budget_seconds']=1800 if cancel else .001;lab_campaign.save(self.root,r);lab_campaign.request_start(self.root,r['id'])
            def stop(spec,folder,*args):
                result=self.fake_turns(spec,folder)
                if cancel:lab_campaign.cancel(self.root,r['id'])
                else:time.sleep(.005)
                return result
            with patch.object(campaign,'readiness',return_value={'ready':True}),patch.object(lab,'supervise',side_effect=stop):lab_campaign.execute(self.root,r['id'],self.ctx)
            value=lab_campaign.read(self.root,r['id']);self.assertEqual(value['status'],'canceled' if cancel else 'partial');self.assertFalse(self.ctx.jobs)
    def test_partial_and_missing_asr_do_not_claim_paired_results(self):
        r=lab_campaign.prepare(self.root,campaign.NAME);c=campaign.comparison(self.root,r)
        self.assertEqual(c['paired_clips'],0);self.assertTrue(all(x['metrics']['transcript_025']['der'] is None for x in c['native']))
        self.assertTrue(all(x['wder'] is None for x in c['assignment']))

    def test_resource_stop_blocks_only_failed_model_and_preserves_completed(self):
        from backend.diarization_resources import ResourceError,LIMIT_BYTES
        r=self.prepare();lab_campaign.request_start(self.root,r['id']);calls=[]
        def limited(spec,folder,*args):
            calls.append(spec['diarizer'])
            self.assertEqual(spec['resources']['rss_gib'],4)
            self.assertEqual(spec['resources']['threads'],4 if spec['diarizer']=='nemotron-3' else 2)
            if len(calls)==3:raise ResourceError('memory_limit_exceeded',{'memory_limit_bytes':LIMIT_BYTES,'peak_ram_bytes':LIMIT_BYTES+1})
            return self.fake_turns(spec,folder)
        with patch.object(campaign,'readiness',return_value={'ready':True}),patch.object(lab,'supervise',side_effect=limited),patch('backend.lab_advisor.consult',return_value={'status':'done'}):
            lab_campaign.execute(self.root,r['id'],self.ctx)
        value=lab_campaign.read(self.root,r['id'])
        self.assertEqual(value['status'],'partial');self.assertIn('nemotron-3',value['blocked_models'])
        self.assertEqual(calls.count('nemotron-3'),2);self.assertEqual(calls.count('community-1'),12)
        self.assertEqual(sum(r['status']=='skipped' for r in value['turn_results']),11)
        self.assertEqual(len(value['assignment_results']),48)
        self.assertEqual(value['diarization_comparison']['paired_clips'],0)
        self.assertTrue(value['diarization_comparison']['individual'])
        self.assertTrue(all(not v['comparative'] for v in value['diarization_comparison']['individual']))

    def test_smoke_resource_stop_has_no_further_inference(self):
        from backend.diarization_resources import ResourceError,LIMIT_BYTES
        r=self.prepare();lab_campaign.request_start(self.root,r['id'])
        with patch.object(campaign,'readiness',return_value={'ready':True}),patch.object(lab,'supervise',side_effect=ResourceError('memory_limit_exceeded',{'memory_limit_bytes':LIMIT_BYTES,'peak_footprint_bytes':LIMIT_BYTES+1})) as spawn:
            lab_campaign.execute(self.root,r['id'],self.ctx)
        result=lab_campaign.read(self.root,r['id'])
        self.assertEqual(spawn.call_count,1);self.assertEqual(result['status'],'partial')
        self.assertFalse(result['memory_compatible']);self.assertFalse(result['turn_results']);self.assertFalse(self.ctx.jobs)

    def test_invalid_origin_skips_replay_without_blocking_native_der(self):
        r=self.prepare();origin=next(iter(r['asr_sources'].values()));origin['sha256']='changed'
        with patch('backend.nemotron_assets.availability',return_value={'available':True}),patch('backend.lab_readiness.community_available',return_value=True),patch.dict(os.environ,{'LOCAL_WHISPER_NEMOTRON_CPU_THREADS':'4'}):
            ready=campaign.readiness(self.root,r)
        self.assertTrue(ready['ready']);self.assertEqual(len(ready['skipped_origins']),1)
        lab_campaign.save(self.root,r);lab_campaign.request_start(self.root,r['id'])
        with patch.object(campaign,'readiness',return_value=ready),patch.object(lab,'supervise',side_effect=self.fake_turns),patch('backend.lab_advisor.consult',return_value={'status':'done'}):
            lab_campaign.execute(self.root,r['id'],self.ctx)
        result=lab_campaign.read(self.root,r['id'])
        self.assertEqual(result['status'],'done');self.assertEqual(len(result['turn_results']),24)
        self.assertEqual(len(result['assignment_results']),92)

    def test_phase_timeout_preserves_global_budget_for_completed_replays(self):
        r=self.prepare();lab_campaign.request_start(self.root,r['id']);calls=0
        def expire(spec,folder,*args):
            nonlocal calls
            calls+=1
            if calls==4:raise TimeoutError('Phase deadline')
            return self.fake_turns(spec,folder)
        with patch.object(campaign,'readiness',return_value={'ready':True}),patch.object(lab,'supervise',side_effect=expire),patch('backend.lab_advisor.consult',return_value={'status':'done'}):
            lab_campaign.execute(self.root,r['id'],self.ctx)
        result=lab_campaign.read(self.root,r['id'])
        self.assertEqual(result['status'],'partial');self.assertTrue(result['diarization_phase_partial'])
        self.assertEqual(len(result['turn_results']),2);self.assertEqual(len(result['assignment_results']),8)


if __name__=='__main__':unittest.main()
