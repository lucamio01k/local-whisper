"""Assignment contracts and followup orchestration without model inference."""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from backend import quality,lab,lab_campaign,lab_followup as f
from backend.lab_diarization import assignment
from backend.lab_suite import seal_snapshot
from backend.storage import atomic_json,digest_file
from tests.test_lab_campaign import fixture_suite,segment

os.environ['LOCAL_WHISPER_LAB_WORKER']='1'


class SpanContracts(unittest.TestCase):
    def test_original_punctuation_case_apostrophe_hyphen_and_times_preserved(self):
        s=segment(text="  I’m here, user-friendly!  ",end=3,words=[{'word':'Im','start':.1,'end':.5},{'word':' here','start':.6,'end':.9},{'word':' userfriendly','start':2,'end':2.5}])
        before=copy.deepcopy(s);turns=[[0,1,'a'],[1,3,'b']]
        result=quality.assign_speakers([s],turns,precision='words')
        self.assertEqual(''.join(v['text'] for v in result),s['text']);self.assertEqual(s,before)
        self.assertEqual(len(result),2)
        self.assertEqual([(w['word'],w['start'],w['end']) for v in result for w in v['words']],[(w['word'],w['start'],w['end']) for w in s['words']])
        self.assertTrue(all(v['word_text_alignment']['status']=='verified' for v in result))
        legacy=quality.assign_speakers([s],turns,precision='words_legacy')
        self.assertEqual(len(legacy),1);self.assertTrue(legacy[0]['alignment_issue'])
        probe=assignment({},[s],{'standard':turns,'exclusive':None},3,'words',{})
        self.assertEqual(probe['assignment_counts']['direct_timed_words'],5)

    def test_ambiguous_merges_splits_digits_omissions_do_not_match(self):
        for text,native,reason in [('now here',['nowhere'],'ambiguous_lexical_boundaries'),('nowhere',['now','here'],'ambiguous_lexical_boundaries'),('25',['twenty-five'],'lexical_mismatch'),('go go',['go'],'lexical_mismatch'),('can not',['cannot'],'ambiguous_lexical_boundaries')]:
            mapped=quality.word_text_spans(text,[{'word':w} for w in native]);self.assertEqual(mapped['reason'],reason)
        self.assertEqual(quality.word_text_spans('Go, go!',[{'word':'go'},{'word':'go'}])['status'],'verified')

    def test_null_word_times_inherit_without_repair_and_chunk_order(self):
        s=segment(text='Hello, unsure. Bye!',end=3,words=[{'word':'Hello','start':.1,'end':.5},{'word':' unsure','start':None,'end':None},{'word':' Bye','start':2,'end':2.5}])
        result=quality.assign_speakers([s,copy.deepcopy(s)],[[0,1,'a'],[1,3,'b']],precision='words')
        self.assertEqual([w['start'] for v in result for w in v['words']],[.1,None,2,.1,None,2])
        self.assertEqual(''.join(v['text'] for v in result),s['text']*2)
        self.assertEqual({v['source_segment_index'] for v in result},{0,1})

    def test_lexical_scorer_uses_same_spans_without_changing_wer(self):
        from backend.lab_metrics import lexical_hypothesis,normalized
        s=segment(text="User-friendly, isn't it?",end=3,words=[{'word':'Userfriendly','start':.1,'end':.5,'speaker':'A'},{'word':' isnt','start':1,'end':1.2,'speaker':'B'},{'word':' it','start':2,'end':2.5,'speaker':'B'}])
        h=lexical_hypothesis([s],[[0,2.8]],3)
        self.assertEqual([t for t,_ in h],normalized(s['text']))
        self.assertEqual([sp for _,sp in h],['A','A','B','B','B'])

    def test_continuous_mapping_is_not_reoptimized_for_windows(self):
        gold={'verified':True,'turns':[[0,120,'a'],[120,240,'b']]}
        score=f.long_scores(gold,[[0,240,'one']],240)
        self.assertEqual(len(score['mapping']),1)
        self.assertEqual(sorted(w['metrics']['transcript_0']['der'] for w in score['windows']),[0.,1.])


class FollowupContracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.ds=fixture_suite(self.root)
        self.patch=patch.object(lab,'LAB_DIR',self.root);self.patch.start()
        self.ctx=SimpleNamespace(jobs={},heavy_job=lambda fn:fn)
        previous={'id':f.SOURCE,'name':'diarization-comparison-en','turn_results':[]}
        for ds in self.ds:
            p=self.root/'campaigns'/f.SOURCE/'turns'/(ds['id']+'-nemotron-3')/'result.json'
            value={'status':'done','turns':{'standard':[[0,1,'old']],'exclusive':None,'device':'metal'},'performance':{'total_seconds':1}}
            atomic_json(p,value);previous['turn_results'].append({'dataset_id':ds['id'],'diarizer':'nemotron-3','status':'done','case_key':ds['id']+'-nemotron-3','turns_sha256':digest_file(p)})
        atomic_json(self.root/'campaigns'/f.SOURCE/'record.json',previous)
    def tearDown(self):self.patch.stop();self.tmp.cleanup()
    def prepare(self):
        r=lab_campaign.prepare(self.root,f.NAME)
        for ds in self.ds:
            for asr in ('turbo','qwen'):
                key=r['id']+ds['id']+asr;p=seal_snapshot(self.root/'origins'/key,{'asr_segments':[segment()]},key)
                r['asr_sources'][ds['id']+':'+asr]={'path':str(p),'key':key,'sha256':digest_file(p)}
        r['long_preparation']={'status':'done','dataset':{**self.ds[0],'duration':600}}
        lab_campaign.save(self.root,r);return r
    def worker(self,spec,folder,*args):
        self.assertEqual(spec['device'],'cpu' if spec['diarizer']=='community-1' else 'metal')
        self.assertNotIn('reference',spec);self.assertNotIn('asr_origin',spec)
        value={'status':'done','turns':{'standard':[[0,1,spec['diarizer']]],'exclusive':None,'device':spec['device']},
               'performance':{'total_seconds':1.,'refiner_seconds':0,'peak_ram_bytes':100,'peak_footprint_bytes':200,'memory_series':[{'seconds':0,'rss_bytes':100,'footprint_bytes':200}]}}
        atomic_json(folder/'result.json',value);return value
    def test_prepare_no_inference_no_download_and_version_contract(self):
        with patch.object(lab,'supervise') as infer,patch('backend.lab_download.download') as download:
            r=lab_campaign.prepare(self.root,f.NAME)
        infer.assert_not_called();download.assert_not_called();self.assertEqual(r['status'],'ready')
        self.assertEqual(len(r['replay_sources']),12);self.assertEqual(r['adapter_identity'],f.adapter_identity())
    def test_long_asset_failure_is_explicit_and_never_infers(self):
        r=self.prepare();r['long_preparation']={'status':'not_prepared'};lab_campaign.save(self.root,r)
        with patch('backend.lab_download.download',side_effect=OSError('fixture offline')),patch.object(lab,'supervise') as infer:
            result=f.prepare_long(self.root,r['id'])
        self.assertEqual(result['status'],'skipped');self.assertIn('fixture offline',result['reason']);infer.assert_not_called()
        self.assertEqual(lab_campaign.read(self.root,r['id'])['status'],'ready')
    def test_preparation_budget_includes_retained_outputs_across_resume(self):
        work=self.root/'owned-preparation';budget=f.PreparationBudget(self.root,work)
        budget.reserve(1000);(self.root/'retained-audio').write_bytes(b'x'*1000)
        resumed=f.PreparationBudget(self.root,work)
        self.assertEqual(resumed.baseline,budget.baseline)
        with self.assertRaisesRegex(ValueError,'100 MB'):resumed.reserve(100_000_000)
    def test_changed_adapter_is_rejected_without_models(self):
        r=self.prepare();r['long_preparation']={'status':'skipped'}
        with patch.object(f.diar,'readiness',return_value={'ready':True,'errors':[]}),patch.object(f,'adapter_identity',return_value={'changed':True}):
            result=f.readiness(self.root,r)
        self.assertFalse(result['ready']);self.assertIn('adapter changed',result['errors'][0])
    def test_full_fake_flow_shared_origins_fixed_devices_and_exports(self):
        r=self.prepare();old=digest_file(self.root/'campaigns'/f.SOURCE/'record.json');lab_campaign.request_start(self.root,r['id'])
        with patch.object(f,'readiness',return_value={'ready':True}),patch.object(lab,'supervise',side_effect=self.worker) as infer,patch('backend.lab_advisor.consult',return_value={'status':'done'}):
            lab_campaign.execute(self.root,r['id'],self.ctx)
        result=lab_campaign.read(self.root,r['id'])
        self.assertEqual(result['status'],'done',result.get('error'));self.assertEqual(infer.call_count,26)
        self.assertEqual(len(result['replay_results']),72);self.assertEqual(len(result['assignment_results']),96)
        self.assertEqual(len(result['long_result']['windows']),5);self.assertFalse(self.ctx.jobs)
        self.assertEqual(result['progress']['cases_completed'],1)
        self.assertEqual(old,digest_file(self.root/'campaigns'/f.SOURCE/'record.json'))
        self.assertTrue(all(v['metrics']['wer']==0 for v in result['replay_results']+result['assignment_results']))
        exported=json.loads(lab_campaign.export(self.root,r['id']));self.assertEqual(len(exported['details']),168)
        self.assertIsNotNone(exported['continuous_detail']);self.assertIsNotNone(exported['continuous_native'])
        self.assertIn('continuous',lab_campaign.export(self.root,r['id'],'csv'))
        detail=next(v for k,v in exported['details'].items() if k.endswith('-replay'))
        self.assertEqual(detail['comparison_turns']['nemotron-3'],detail['turns']['standard'])
    def test_cpu_smoke_memory_failure_does_not_stop_native_or_continuous(self):
        from backend.diarization_resources import ResourceError,LIMIT_BYTES
        r=self.prepare();lab_campaign.request_start(self.root,r['id']);calls=[]
        def limited(spec,folder,*args):
            calls.append(spec['diarizer'])
            if spec['diarizer']=='community-1':raise ResourceError('memory_limit_exceeded',{'memory_limit_bytes':LIMIT_BYTES,'peak_footprint_bytes':LIMIT_BYTES+1})
            return self.worker(spec,folder)
        with patch.object(f,'readiness',return_value={'ready':True}),patch.object(lab,'supervise',side_effect=limited),patch('backend.lab_advisor.consult',return_value={'status':'done'}):lab_campaign.execute(self.root,r['id'],self.ctx)
        result=lab_campaign.read(self.root,r['id']);self.assertEqual(result['status'],'partial')
        self.assertEqual(calls.count('community-1'),1);self.assertEqual(result['long_result']['status'],'done')
        self.assertEqual(result['diarization_comparison']['paired_clips'],0)
    def test_native_memory_failure_skips_continuous(self):
        from backend.diarization_resources import ResourceError
        r=self.prepare();lab_campaign.request_start(self.root,r['id']);calls=[]
        def limited(spec,folder,*args):
            calls.append(spec['diarizer'])
            if spec['diarizer']=='nemotron-3':raise ResourceError('memory_limit_exceeded',{})
            return self.worker(spec,folder)
        with patch.object(f,'readiness',return_value={'ready':True}),patch.object(lab,'supervise',side_effect=limited),patch('backend.lab_advisor.consult',return_value={'status':'done'}):lab_campaign.execute(self.root,r['id'],self.ctx)
        result=lab_campaign.read(self.root,r['id'])
        self.assertEqual(calls.count('nemotron-3'),1);self.assertEqual(result['long_result']['status'],'skipped')

    def test_continuous_reporting_preserves_raw_and_uses_native_peak(self):
        r=self.prepare();r['long_result']={'status':'done','performance':{'peak_ram_bytes':100,'peak_footprint_bytes':200}}
        p=self.root/'campaigns'/r['id']/'long'/'result.json'
        atomic_json(p,{'turns':{'peak_ram_bytes':500,'peak_footprint_bytes':600,'memory_samples':3}})
        before=digest_file(p);value=f.continuous_reporting(self.root,r)
        self.assertEqual(value['performance']['peak_ram_bytes'],500)
        self.assertEqual(r['long_result']['performance']['peak_ram_bytes'],100);self.assertEqual(digest_file(p),before)

    def test_cancel_and_deadline_cleanup(self):
        for cancel in (True,False):
            r=self.prepare();r['budget_seconds']=1800 if cancel else .000001;lab_campaign.save(self.root,r);lab_campaign.request_start(self.root,r['id'])
            if cancel:lab_campaign.cancel(self.root,r['id'])
            with patch.object(f,'readiness',return_value={'ready':True}),patch.object(lab,'supervise') as infer:lab_campaign.execute(self.root,r['id'],self.ctx)
            result=lab_campaign.read(self.root,r['id']);self.assertEqual(result['status'],'canceled' if cancel else 'partial');self.assertFalse(self.ctx.jobs);infer.assert_not_called()
