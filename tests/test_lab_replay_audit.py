"""Replay-only campaign, real metric code on tiny fixtures, no model inference."""
import copy
import csv
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from backend import lab,lab_campaign as campaign,lab_replay_audit as audit
from backend.storage import atomic_json,digest_file
from backend.lab_suite import seal_snapshot
from tests.test_lab_campaign import fixture_suite,segment


class Probes(unittest.TestCase):
    def test_human_input_sanitized_and_labels_score_only(self):
        from backend.quality import assign_speakers
        gold={'verified':True,'text':'Hello bye','turns':[[0,1,'G'],[1,2,'H']],
              'words':[{'word':'Hello','start':.1,'end':.8,'speaker':'G','private':'never sent'},
                       {'word':'bye','start':1.1,'end':1.8,'speaker':'H'}]}
        turns={'standard':[[0,1,'x'],[1,2,'y']],'exclusive':None}
        seen=[]
        def spy(inputs,*args):
            seen.append(copy.deepcopy(inputs))
            self.assertTrue(all(set(w)=={'word','start','end'} for s in inputs for w in s['words']))
            self.assertTrue(all('speaker' not in s for s in inputs))
            return assign_speakers(inputs,*args)
        with patch('backend.quality.assign_speakers',side_effect=spy):
            first=audit.human_probes(gold,turns,2,{'Speaker 1':'G','Speaker 2':'H'})
            gold['words'][0]['speaker']='wrong'
            second=audit.human_probes(gold,turns,2,{'Speaker 1':'G','Speaker 2':'H'})
        self.assertEqual(seen[0],seen[1]);self.assertEqual(first['segments'],second['segments'])
        self.assertEqual(first['errors'],0);self.assertEqual(second['errors'],1)

    def test_null_times_overlap_uem_and_no_invented_intervals(self):
        gold={'verified':True,'turns':[[0,.8,'a'],[.5,1,'b']], 'uem':[[0,1]],
              'words':[{'word':'one','start':.1,'end':.8,'speaker':'a'},
                       {'word':'two','start':.5,'end':.9,'speaker':'b'},
                       {'word':'null','start':None,'end':None,'speaker':'a'},
                       {'word':'outside','start':2,'end':3,'speaker':'a'}]}
        result=audit.human_probes(gold,{'standard':[],'exclusive':None},3,{})
        self.assertEqual(result['words'],2);self.assertEqual(result['unassigned_words'],2)
        self.assertEqual(result['coverage'],.5);self.assertEqual(result['diagnostics']['overlap']['words'],2)
        self.assertEqual(result['diagnostics']['cross_boundary']['words'],1)
        self.assertEqual([(s['start'],s['end']) for s in result['probe_input']],[(.1,.8),(.5,.9)])


class ReplayCampaign(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.ds=fixture_suite(self.root)
        self.ctx=SimpleNamespace(jobs={},heavy_job=lambda fn:fn)
        self.labpatch=patch.object(lab,'LAB_DIR',self.root);self.labpatch.start()
        old={'id':audit.FOLLOWUP,'status':'done','datasets':self.ds,'asr_sources':{},'turn_results':[]}
        phases=[]
        for split in ('calibration','evaluation'):
            rid='a'*32 if split=='calibration' else 'b'*32;preps=[]
            for ds in self.ds:
                if ds['split']!=split:continue
                for asr in audit.ASRS:
                    key=ds['id']+asr;p=seal_snapshot(self.root/'asr-origins'/key,{'asr_segments':[segment()], 'performance':{'total_seconds':10}},key)
                    if asr=='v3':preps.append({'dataset_id':ds['id'],'asr_key':key})
                    else:old['asr_sources'][ds['id']+':'+asr]={'path':str(p),'key':key,'sha256':digest_file(p)}
                for model in audit.MODELS:
                    case_key=ds['id']+'-'+model;p=self.root/'campaigns'/audit.FOLLOWUP/'turns'/case_key/'result.json'
                    turns={'standard':[[0,1,'x']],'exclusive':None,'device':'cpu' if model=='community-1' else 'metal'}
                    atomic_json(p,{'turns':turns,'performance':{'total_seconds':2}})
                    score={'der':0.,'speaker_seconds':1.,'error_seconds':0.,'confusion_seconds':0.,'missed_seconds':0.,'false_alarm_seconds':0.}
                    old['turn_results'].append({'case_key':case_key,'dataset_id':ds['id'],'diarizer':model,'status':'done','turns_sha256':digest_file(p),
                        'native_metrics':{k:score for k in ('transcript_025','transcript_0','words_025','words_0')},'performance':{'total_seconds':2}})
            atomic_json(self.root/'runs'/rid/'record.json',{'datasets':[d for d in self.ds if d['split']==split],'pipeline':{'model':'large-v3'},'preparations':preps})
            phases.append({'number':1 if split=='calibration' else 3,'asr_id':'v3','run_id':rid})
        atomic_json(self.root/'campaigns'/audit.FOLLOWUP/'record.json',old)
        atomic_json(self.root/'campaigns'/audit.ASR_CAMPAIGN/'record.json',{'phases':phases})
    def tearDown(self):self.labpatch.stop();self.tmp.cleanup()
    def prepare(self):return campaign.prepare(self.root,audit.NAME)
    def fake_supervise(self,spec,folder,*args):
        self.assertEqual(spec['resources']['threads'],2);self.assertEqual(spec['resources']['rss_gib'],4)
        self.assertEqual(spec['operation'],'replay_audit');self.assertNotIn('pipeline',spec)
        return audit.worker(spec)
    def run_campaign(self,r):
        campaign.request_start(self.root,r['id'])
        with patch.object(audit,'preflight',return_value={'available':True}),patch.object(lab,'supervise',side_effect=self.fake_supervise),patch('backend.lab_advisor.consult',return_value={'status':'unavailable'}):campaign.execute(self.root,r['id'],self.ctx)
        return campaign.read(self.root,r['id'])
    def test_prepare_readiness_no_inference_and_large_v3_reuse(self):
        with patch.object(lab,'supervise') as supervise,patch('backend.lab_download.download') as download:
            r=self.prepare()
        supervise.assert_not_called();download.assert_not_called()
        self.assertEqual(len(r['asr_sources']),36);self.assertEqual(len(r['turn_sources']),24)
        with patch.object(audit,'preflight',return_value={'available':True}):ready=audit.readiness(self.root,r)
        self.assertTrue(ready['ready']);self.assertEqual(ready['excluded_sources'],{})
        self.assertFalse(ready['models_loaded'])
    def test_all_168_cases_mapping_export_and_originals_unchanged(self):
        r=self.prepare();old=digest_file(self.root/'campaigns'/audit.FOLLOWUP/'record.json')
        result=self.run_campaign(r)
        self.assertEqual(result['status'],'done',result.get('error'));self.assertEqual(len(result['assignment_results']),144)
        self.assertEqual(len(result['probe_results']),24);self.assertEqual(len(result['mappings']),24)
        self.assertEqual(result['audit_comparison']['paired_clips'],12);self.assertEqual(len(result['worker_performance']),24)
        self.assertTrue(all(v['metrics']['wer']==0 for v in result['assignment_results']))
        self.assertTrue(all(v['errors']==0 for v in result['probe_results']))
        self.assertEqual(old,digest_file(self.root/'campaigns'/audit.FOLLOWUP/'record.json'));self.assertFalse(self.ctx.jobs)
        exported=json.loads(campaign.export(self.root,r['id']));self.assertEqual(len(exported['details']),168)
        self.assertEqual(len(list(csv.DictReader(io.StringIO(campaign.export(self.root,r['id'],'csv'))))),168)
        row=next(v for v in result['audit_comparison']['matrix'] if v['split']=='evaluation' and v['channel']=='all')
        self.assertEqual(row['all_asr_words'],6);self.assertEqual(row['all_asr_wder'],0)
        detail=audit.case(self.root,r['id'],result['assignment_results'][0]['case_key'])
        self.assertEqual(detail['source'][0]['words'][0]['start'],.1)
    def test_invalid_source_excluded_not_regenerated(self):
        r=self.prepare();source=next(v for k,v in r['asr_sources'].items() if k.endswith(':v3'))
        Path(source['path']).write_text('{}')
        result=self.run_campaign(r)
        self.assertEqual(result['status'],'partial');self.assertEqual(len(result['assignment_results']),140)
        self.assertEqual(result['audit_comparison']['paired_clips'],11)
        self.assertTrue(result['exclusions'])
    def test_native_der_uses_paired_completed_sources_even_when_partial(self):
        r=self.prepare();source=r['turn_sources'][self.ds[0]['id']+':nemotron-3']
        Path(source['path']).write_text('{}')
        result=self.run_campaign(r)
        self.assertEqual(result['status'],'partial')
        native=[v for v in result['audit_comparison']['native'] if v['split']=='calibration' and v['channel']=='all']
        self.assertEqual([v['clips'] for v in native],[5,5])

    def test_cancel_global_deadline_and_wall_deadline(self):
        for canceled in (True,False):
            r=self.prepare();r['budget_seconds']=900 if canceled else -1;campaign.save(self.root,r);campaign.request_start(self.root,r['id'])
            if canceled:campaign.cancel(self.root,r['id'])
            with patch.object(audit,'preflight',return_value={'available':True}),patch.object(lab,'supervise') as infer:campaign.execute(self.root,r['id'],self.ctx)
            result=campaign.read(self.root,r['id']);self.assertEqual(result['status'],'canceled' if canceled else 'partial');infer.assert_not_called()
        spec={'root':str(self.root),'campaign_id':r['id'],'dataset_id':self.ds[0]['id'],'phase':1,'directory':str(self.root/'case'),
              'deadline':time.monotonic()+60,'wall_deadline':time.time()-1}
        with self.assertRaises(TimeoutError):audit.worker(spec)
    def test_completed_rows_recovered_after_worker_timeout(self):
        r=self.prepare();campaign.request_start(self.root,r['id'])
        def completed_then_timeout(spec,folder,*args):
            audit.worker(spec)
            raise TimeoutError('fixture after completed cases')
        with patch.object(audit,'preflight',return_value={'available':True}),patch.object(lab,'supervise',side_effect=completed_then_timeout),patch('backend.lab_advisor.consult',return_value={'status':'unavailable'}):campaign.execute(self.root,r['id'],self.ctx)
        result=campaign.read(self.root,r['id']);self.assertEqual(result['status'],'partial');self.assertEqual(len(result['assignment_results']),144)
        self.assertEqual(len(result['probe_results']),24)
    def test_model_modules_not_imported_by_scoring_dispatch(self):
        from backend.lab_worker import run
        r=self.prepare();spec={'operation':'replay_audit','root':str(self.root),'campaign_id':r['id'],'dataset_id':self.ds[0]['id'],'phase':1,
                'directory':str(self.root/'single'),'deadline':time.monotonic()+60,'wall_deadline':time.time()+60,'resources':{'threads':2}}
        with patch.dict('sys.modules',{'backend.main':None,'backend.engine':None,'backend.runner':None}):value=run(spec)
        self.assertEqual(len(value['rows']),12)
    def test_permuted_native_labels_and_absent_metrics(self):
        gold={'verified':True,'turns':[[0,1,'g']], 'text':'hello','words':[{'word':'hello','start':.1,'end':.8,'speaker':'g'}]}
        for label in ('zzz','arbitrary'):
            turns={'standard':[[0,1,label]],'exclusive':None};mapping=audit.mapping_for(gold,turns,1)
            self.assertEqual(audit.human_probes(gold,turns,1,mapping)['errors'],0)
        r=self.prepare();summary=audit.comparison(r)
        self.assertTrue(all(v['all_asr_wder'] is None for v in summary['matrix']))
        self.assertTrue(all(v['recommendation']=='insufficient_evidence' for v in summary['recommendations']))
