"""Regressioni: job_id negli URL, upload interrotti, eliminazione audio, errori YouTube."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
from backend import main


class HardeningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / 'uploads'
        self.root.mkdir()
        self.addCleanup(self.temp.cleanup)
        for name, value in [('UPLOAD_DIR', self.root), ('jobs', {}), ('job_processes', {}),
                            ('CONFIG_FILE', Path(self.temp.name) / 'config.json')]:
            p = patch.object(main, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_job_dir_rejects_traversal(self):
        for bad in ('..', '.', '', 'a/b', '../x', '.hidden', 'a b'):
            with self.assertRaises(HTTPException, msg=bad):
                main._job_dir(bad)
        self.assertEqual(main._job_dir('3f2b-ab_C9'), self.root / '3f2b-ab_C9')

    def test_audio_endpoint_does_not_leave_uploads(self):
        (Path(self.temp.name) / 'audio.wav').write_bytes(b'secret')
        response = TestClient(main.app).get('/api/audio/%2E%2E')
        self.assertEqual(response.status_code, 404)

    def test_oversized_upload_leaves_no_job(self):
        with patch.object(main, 'MAX_UPLOAD_BYTES', 10), patch.object(main, 'UPLOAD_CHUNK_BYTES', 4):
            response = TestClient(main.app).post(
                '/api/transcribe',
                data={'model_name': 'tiny', 'transcription_backend': 'faster_whisper', 'diarize': 'false'},
                files={'file': ('a.wav', b'0' * 64, 'audio/wav')})
        self.assertEqual(response.status_code, 413)
        self.assertEqual(main.jobs, {})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_interrupted_upload_leaves_no_job(self):
        class Broken(Exception):
            pass

        async def broken_read(self, size=-1):
            raise Broken()

        with patch('starlette.datastructures.UploadFile.read', broken_read):
            with self.assertRaises(Broken):
                TestClient(main.app).post(
                    '/api/transcribe',
                    data={'model_name': 'tiny', 'transcription_backend': 'faster_whisper', 'diarize': 'false'},
                    files={'file': ('a.wav', b'0' * 64, 'audio/wav')})
        self.assertEqual(main.jobs, {})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_delete_audio_removes_normalized_copy(self):
        folder = self.root / 'job'
        folder.mkdir()
        for name in ('audio.mp3', 'normalized.wav', 'normalized.json'):
            (folder / name).write_bytes(b'x')
        main.jobs['job'] = dict(status='done', segments=[dict(id=1, start=0, end=1, text='a', speaker=None)],
                                audio_url='/api/audio/job')
        main.save_job_to_disk('job')
        response = TestClient(main.app).delete('/api/jobs/job/audio')
        self.assertEqual(response.status_code, 200)
        for name in ('audio.mp3', 'normalized.wav', 'normalized.json'):
            self.assertFalse((folder / name).exists(), name)
        self.assertEqual(TestClient(main.app).get('/api/audio/job').status_code, 404)

    def test_restart_message_mentions_qwen_only_for_qwen(self):
        folder = self.root / 'fw'
        folder.mkdir()
        main.jobs['fw'] = dict(status='processing', transcription_backend='faster_whisper', segments=[])
        main.save_job_to_disk('fw')
        main.jobs.clear()
        main.load_jobs_from_disk()
        self.assertEqual(main.jobs['fw']['status'], 'error')
        self.assertNotIn('Qwen', main.jobs['fw']['error'])

    def test_youtube_download_error_is_persisted(self):
        import sys
        import types

        class FailingYDL:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, *args, **kwargs):
                raise RuntimeError('video non disponibile')

        fake = types.SimpleNamespace(YoutubeDL=FailingYDL)
        with patch.dict(sys.modules, {'yt_dlp': fake}):
            response = TestClient(main.app).post(
                '/api/transcribe',
                data={'model_name': 'tiny', 'transcription_backend': 'faster_whisper', 'diarize': 'false',
                      'youtube_url': 'https://example.invalid/v'})
        self.assertEqual(response.status_code, 200, response.text)
        job_id = response.json()['job_id']
        self.assertEqual(main.jobs[job_id]['status'], 'error')
        main.jobs.clear()
        main.load_jobs_from_disk()
        self.assertEqual(main.jobs[job_id]['status'], 'error')
        self.assertIn('video non disponibile', main.jobs[job_id]['error'])

    def test_desktop_close_terminates_workers(self):
        import subprocess
        import sys
        from backend import desktop
        proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        main.jobs['w'] = dict(status='processing')
        main.job_processes['w'] = proc
        desktop._stop_workers()
        self.assertTrue(main.jobs['w']['cancel_requested'])
        self.assertIsNotNone(proc.wait(timeout=5))


if __name__ == '__main__':
    unittest.main()
