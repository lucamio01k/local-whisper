import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from backend import main, cli
from backend.media import SUPPORTED_MEDIA_SUFFIXES


class MediaFormatTests(unittest.TestCase):
    def test_all_extensions_upload_and_remain_discoverable(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(main, 'UPLOAD_DIR', Path(folder)), \
             patch.object(main, 'jobs', {}), patch.object(main, 'load_config', return_value={}), \
             patch.object(main, '_run_transcription'):
            client = TestClient(main.app)
            for suffix in SUPPORTED_MEDIA_SUFFIXES:
                with self.subTest(suffix=suffix):
                    response = client.post('/api/transcribe', data={'diarize': 'false'},
                        files={'file': ('sample'+suffix.upper(), b'mocked-inference', 'application/octet-stream')})
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(main._find_audio_file(response.json()['job_id']).suffix, suffix)
            response = client.post('/api/transcribe', data={'diarize': 'false'},
                files={'file': ('sample.pdf', b'not-audio', 'application/pdf')})
            self.assertEqual(response.status_code, 400)

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg required for actual codec round-trip')
    def test_real_codecs_upload_normalize_and_play(self):
        cases = [('aac', 'aac'), ('flac', 'flac'), ('aiff', 'pcm_s16be'), ('caf', 'pcm_s16le'),
                 ('wma', 'wmav2'), ('wv', 'wavpack'), ('oga', 'flac'), ('m4b', 'alac')]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            uploads = root / 'uploads'
            uploads.mkdir()
            def normalize(job_id, audio, *args, **kwargs):
                main._prepare_diarization_audio(job_id, audio)
                main.jobs[job_id]['status'] = 'done'
            with patch.object(main, 'UPLOAD_DIR', uploads), patch.object(main, 'jobs', {}), \
                 patch.object(main, 'load_config', return_value={}), patch.object(main, '_run_transcription', side_effect=normalize):
                client = TestClient(main.app)
                for ext, codec in cases:
                    with self.subTest(ext=ext):
                        source = root / ('sample.' + ext)
                        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                            'sine=frequency=440:duration=0.3', '-ar', '44100', '-ac', '1', '-c:a', codec, str(source)],
                            check=True, capture_output=True)
                        response = client.post('/api/transcribe', data={'diarize': 'false'},
                            files={'file': (source.name.upper(), source.read_bytes(), 'application/octet-stream')})
                        self.assertEqual(response.status_code, 200, response.text)
                        jid = response.json()['job_id']
                        with wave.open(str(uploads/jid/'normalized.wav')) as audio:
                            self.assertEqual((audio.getframerate(), audio.getnchannels()), (16000, 1))
                            self.assertGreater(audio.getnframes(), 0)
                        playback = client.get('/api/audio/' + jid)
                        self.assertEqual(playback.status_code, 200)
                        self.assertEqual(playback.content[:4], b'fLaC' if ext == 'flac' else b'RIFF')

    def test_cli_accepts_aac_uppercase_and_new_formats(self):
        result = dict(segments=[dict(start=0, end=1, text='test', speaker=None)],
            language='it', duration=1, model='small', backend='faster_whisper', metrics={},
            diarization_ran=False, diarization_error=None)
        with tempfile.TemporaryDirectory() as folder, patch.object(main, 'load_config', return_value={}), \
             patch.object(cli, 'run_file', return_value=result):
            root = Path(folder)
            for suffix in ('.AAC', '.flac', '.aiff', '.caf', '.wma', '.amr', '.m4b'):
                source = root / ('audio'+suffix)
                source.write_bytes(b'mocked-inference')
                output = root / ('result-'+suffix[1:])
                args = cli.build_parser().parse_args(['transcribe', str(source), '--output', str(output), '--no-diarize'])
                self.assertEqual(cli.transcribe(args), 0)
                self.assertTrue((output / 'transcript.txt').exists())
