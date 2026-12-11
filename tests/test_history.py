import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from backend import main
from backend.storage import atomic_json


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name, value in [('UPLOAD_DIR', self.root), ('jobs', {}), ('_JOB_DISK_CACHE', {})]:
            patcher = patch.object(main, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.folder = self.root / 'history-test'
        self.folder.mkdir()
        self.segments = [dict(id=1, start=0, end=1, text='test', speaker='Speaker 1')]
        atomic_json(self.folder / 'meta.json', dict(status='done', title='Original', created_at='2026-10-23'))
        atomic_json(self.folder / 'transcript.json', self.segments)
        main.load_jobs_from_disk()

    def test_unchanged_history_does_not_reparse_transcripts_or_diagnostics(self):
        with patch.object(main, '_load_job_locked', side_effect=AssertionError('reloaded unchanged job')):
            for _ in range(3):
                self.assertEqual(main.get_history()[0]['segment_count'], 1)
                self.assertEqual(main.get_job('history-test')['segments'], self.segments)

    def test_external_metadata_and_legacy_transcript_edits_remain_visible(self):
        atomic_json(self.folder / 'meta.json', dict(status='done', title='New title'))
        self.assertEqual(main.get_history()[0]['title'], 'New title')
        atomic_json(self.folder / 'transcript.json', self.segments * 2)
        self.assertEqual(main.get_history()[0]['segment_count'], 2)

    def test_new_revision_invalidates_cache(self):
        from backend.storage import commit
        record = commit(self.folder, self.segments * 3, dict(status='done', title='Revision'), 'test')
        self.assertEqual(main.get_job('history-test')['version'], record['version'])
        self.assertEqual(main.get_history()[0]['segment_count'], 3)

    def test_live_job_is_not_replaced_by_persisted_interrupted_state(self):
        main.jobs['history-test'].update(status='processing', progress=42)
        atomic_json(self.folder / 'meta.json', dict(status='queued', title='Queued'))
        self.assertTrue(main._load_job_from_disk('history-test'))
        self.assertEqual(main.jobs['history-test']['status'], 'processing')
        self.assertEqual(main.get_history()[0]['progress'], 42)

    def test_missing_audio_invalidates_cached_audio_url(self):
        (self.folder / 'audio.wav').write_bytes(b'audio')
        self.assertTrue(main.get_history()[0]['has_audio'])
        (self.folder / 'audio.wav').unlink()
        self.assertFalse(main.get_history()[0]['has_audio'])

    def test_corrupt_job_does_not_hide_other_jobs(self):
        (self.folder / 'transcript.json').write_text('{broken')
        history = main.get_history()
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]['title'], 'Original')

    def test_recreated_memory_job_is_reloaded_and_delete_clears_cache(self):
        main.jobs['history-test'] = dict(status='done', title='Stale')
        self.assertEqual(main.get_history()[0]['title'], 'Original')
        main.delete_job('history-test')
        self.assertNotIn('history-test', main._JOB_DISK_CACHE)
