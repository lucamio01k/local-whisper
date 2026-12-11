"""No heavy models; complete tree, independent memory counters and fail-closed sampling."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from backend import diarization_resources as r


class ResourceTests(unittest.TestCase):
    def test_policy_fixed_without_silent_memory_increase(self):
        self.assertEqual(r.policy('nemotron-3')['threads'],4)
        self.assertEqual(r.policy('community-1')['threads'],2)
        for model in ('nemotron-3','community-1'):
            self.assertEqual(r.policy(model)['memory_limit_bytes'],4*1024**3)
            self.assertEqual(r.policy(model)['monitor_interval_seconds'],.25)

    def test_tree_excludes_parent_siblings_sums_descendants(self):
        output='10 1 100\n11 10 200\n12 11 300\n20 1 900\n'
        with patch.object(r.subprocess,'run',return_value=SimpleNamespace(stdout=output)),patch.object(r,'process_memory_bytes',side_effect=lambda pid:pid*10):
            s=r.sample_tree(10)
        self.assertEqual(s['pids'],[10,11,12]);self.assertEqual(s['rss_bytes'],600*1024)
        self.assertEqual(s['footprint_bytes'],330);self.assertTrue(s['complete'])

    def test_independent_counters_not_added_and_threshold_exact(self):
        watch=r.MemoryWatch()
        s={'pids':[1],'complete':True,'rss_bytes':r.LIMIT_BYTES,'footprint_bytes':r.LIMIT_BYTES}
        with patch.object(r,'sample_tree',return_value=s):watch.observe(1)
        for key in ('rss_bytes','footprint_bytes'):
            with patch.object(r,'sample_tree',return_value={**s,key:r.LIMIT_BYTES+1}):
                with self.assertRaises(r.ResourceError) as exc:watch.observe(1)
            self.assertEqual(exc.exception.reason,'memory_limit_exceeded')

    def test_three_missing_samples_and_recovery_reset(self):
        watch=r.MemoryWatch();bad={'pids':[1],'complete':False,'rss_bytes':100,'footprint_bytes':None}
        good={**bad,'complete':True,'footprint_bytes':200}
        with patch.object(r,'sample_tree',side_effect=[bad,bad,good,bad,bad,bad]):
            for _ in range(5):watch.observe(1)
            with self.assertRaisesRegex(r.ResourceError,'memory_monitor_unavailable'):watch.observe(1)
        self.assertEqual(watch.summary()['memory_complete_samples'],1)

    def test_child_exit_not_misclassified_as_monitor_loss(self):
        with patch.object(r.subprocess,'run',return_value=SimpleNamespace(stdout='10 1 100\n11 10 200\n')),\
             patch.object(r,'process_memory_bytes',side_effect=[123,None]),patch.object(r.os,'kill',side_effect=ProcessLookupError):
            s=r.sample_tree(10)
        self.assertTrue(s['complete']);self.assertEqual(s['footprint_bytes'],123)

    def test_require_monitor_before_inference(self):
        with patch.object(r,'preflight',return_value={'available':False}):
            with self.assertRaisesRegex(r.ResourceError,'memory_monitor_unavailable'):r.MemoryWatch().require_monitor()
