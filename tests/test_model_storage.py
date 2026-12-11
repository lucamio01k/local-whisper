"""Elenco e eliminazione dei modelli scaricati (Impostazioni > Modelli scaricati)."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from backend import main, model_storage


class ModelStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.models, self.hf = root / 'models_cache', root / 'hf'
        blob = self.models / 'models--Systran--faster-whisper-small' / 'blobs' / 'abc'
        blob.parent.mkdir(parents=True)
        blob.write_bytes(b'x' * 1000)
        snap = self.models / 'models--Systran--faster-whisper-small' / 'snapshots' / 'r1'
        snap.mkdir(parents=True)
        (snap / 'model.bin').symlink_to(blob)
        (self.models / 'whisper.cpp').mkdir()
        (self.models / 'whisper.cpp' / 'ggml-small.bin').write_bytes(b'y' * 500)
        (self.hf / 'models--pyannote--speaker-diarization-community-1').mkdir(parents=True)
        (self.hf / 'models--other--llm').mkdir(parents=True)
        self.temp_outside = root / 'keep.txt'
        self.temp_outside.write_text('keep')

    def test_lists_sizes_without_double_counting_symlinks(self):
        entries = {e['id']: e for e in model_storage.list_entries(self.models, self.hf)}
        self.assertEqual(entries['app:models--Systran--faster-whisper-small']['size_bytes'], 1000)
        self.assertEqual(entries['app:whisper.cpp/ggml-small.bin']['size_bytes'], 500)
        self.assertIn('hf:models--pyannote--speaker-diarization-community-1', entries)
        self.assertNotIn('hf:models--other--llm', entries)

    def test_delete_only_listed_entries(self):
        with self.assertRaises(KeyError):
            model_storage.delete_entry('app:../keep.txt', self.models, self.hf)
        with self.assertRaises(KeyError):
            model_storage.delete_entry('hf:models--other--llm', self.models, self.hf)
        model_storage.delete_entry('app:whisper.cpp/ggml-small.bin', self.models, self.hf)
        self.assertFalse((self.models / 'whisper.cpp' / 'ggml-small.bin').exists())
        self.assertTrue(self.temp_outside.exists())

    def test_api_refuses_delete_during_active_job(self):
        with patch.object(main, 'MODELS_DIR', self.models), \
             patch.object(main, 'jobs', {'j': {'status': 'processing'}}), \
             patch('huggingface_hub.constants.HF_HUB_CACHE', str(self.hf)):
            client = TestClient(main.app)
            self.assertEqual(client.get('/api/storage').json()['total_bytes'], 1500)
            self.assertEqual(client.delete('/api/storage/app:whisper.cpp/ggml-small.bin').status_code, 409)
            main.jobs.clear()
            response = client.delete('/api/storage/app:whisper.cpp/ggml-small.bin')
            self.assertEqual(response.json()['freed_bytes'], 500)
            self.assertEqual(client.delete('/api/storage/app:nope').status_code, 404)
