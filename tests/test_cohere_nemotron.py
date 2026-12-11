"""Cohere Transcribe 2 and Nemotron 3 integration without MLX or model weights."""
import json
import types
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException

from backend import cohere_worker, main
from backend.nemotron_diarizer import speaker_columns, turns_from_probs
from backend.quality import assign_speakers


def test_plan_chunks_cover_audio_and_cut_in_silence():
    rate = cohere_worker.SAMPLE_RATE
    samples = np.ones(80 * rate, dtype=np.float32) * .3
    samples[int(32.0 * rate):int(32.2 * rate)] = 0  # pause inside the 30-35 s search window
    chunks = cohere_worker.plan_chunks(samples)
    assert chunks[0][0] == 0 and chunks[-1][1] == pytest.approx(80)
    assert all(b - a <= cohere_worker.MAX_CHUNK_SECONDS + 1e-6 for a, b in chunks)
    assert all(chunks[i][1] == chunks[i + 1][0] for i in range(len(chunks) - 1))
    assert 32.0 <= chunks[0][1] <= 32.2


def test_short_audio_is_one_chunk():
    samples = np.zeros(10 * cohere_worker.SAMPLE_RATE, dtype=np.float32)
    assert cohere_worker.plan_chunks(samples) == [(0.0, 10.0)]


def test_words_become_sentence_segments_matching_text():
    words = [dict(word=w, start=i * .5, end=i * .5 + .4) for i, w in enumerate(['Ciao', 'a', 'tutti.', 'Come', 'state?', 'Bene'])]
    segments = cohere_worker.words_to_segments(words)
    assert [s['text'] for s in segments] == ['Ciao a tutti.', 'Come state?', 'Bene']
    assert segments[1]['start'] == 1.5 and segments[1]['end'] == 2.4
    # The app's word-level speaker assignment accepts the text/word contract.
    turns = [(0, 1.45, 'a'), (1.45, 3.0, 'b')]
    result = assign_speakers(segments, turns, None, 'words')
    assert [s['speaker'] for s in result] == ['Speaker 1', 'Speaker 2', 'Speaker 2']


def test_long_run_without_punctuation_is_split():
    words = [dict(word='parola', start=i, end=i + .5) for i in range(70)]
    segments = cohere_worker.words_to_segments(words, max_seconds=30)
    assert len(segments) == 3 and all(s['end'] - s['start'] <= 30.5 for s in segments)


def test_chunk_words_offsets_and_skips_empty():
    result = types.SimpleNamespace(segments=[{'words': [
        {'word': ' Ciao', 'start': .1, 'end': .4}, {'word': ' ', 'start': .4, 'end': .5},
        {'word': 'mondo', 'start': .5, 'end': 9.0}]}])
    words = cohere_worker.chunk_words(result, 30.0, 35.0)
    assert [w['word'] for w in words] == ['Ciao', 'mondo']
    assert words[0]['start'] == 30.1 and words[1]['end'] == 35.0


def test_worker_writes_segments_with_fake_model(tmp_path, monkeypatch):
    audio = tmp_path / 'a.wav'
    with wave.open(str(audio), 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(np.zeros(16000 * 40, dtype='<i2').tobytes())
    calls = []

    class Model:
        def generate(self, clip, **kwargs):
            calls.append(kwargs)
            n = len(clip) / 16000
            return types.SimpleNamespace(text='Uno due.', segments=[{'words': [
                {'word': 'Uno', 'start': 0, 'end': n / 3}, {'word': 'due.', 'start': n / 3, 'end': n / 2}]}])

    fake_mx = types.SimpleNamespace(clear_cache=lambda: None, set_cache_limit=lambda n: None)
    monkeypatch.setitem(__import__('sys').modules, 'mlx', types.SimpleNamespace(core=fake_mx))
    monkeypatch.setitem(__import__('sys').modules, 'mlx.core', fake_mx)
    monkeypatch.setitem(__import__('sys').modules, 'mlx_audio.stt', types.SimpleNamespace(load=lambda path: Model()))
    monkeypatch.setitem(__import__('sys').modules, 'mlx_audio', types.SimpleNamespace())
    output = tmp_path / 'out.json'
    result = cohere_worker.run(dict(audio=str(audio), language='it', model_path='x', duration=40), output)
    assert result['ok'] and len(calls) == 2 and calls[0]['language'] == 'it'
    assert calls[0]['word_timestamps'] is True and calls[0]['transcript_mode'] == 'verbatim'
    assert [s['id'] for s in result['segments']] == [1, 2]
    assert result['segments'][1]['start'] >= 35 - 5
    progress = json.loads(Path(str(output) + '.progress').read_text())
    assert progress['end'] == pytest.approx(40)
    # Unsupported language codes fall back to automatic selection.
    calls.clear()
    cohere_worker.run(dict(audio=str(audio), language='ru', model_path='x'), output)
    assert calls[0]['language'] == 'auto'


def test_nemotron_turns_exclusive_and_overlap():
    stride = .08
    probs = np.zeros((100, 8), dtype=np.float32)
    probs[0:50, 2] = .9   # speaker in slot 3
    probs[40:100, 5] = .8  # speaker in slot 6, overlap 40-50
    probs[45:47, 7] = .99  # residual (< 1 s) speaker
    standard, exclusive = turns_from_probs(probs, stride)
    assert {t[2] for t in standard} == {'nemotron_3', 'nemotron_6'}
    assert exclusive[0][2] == 'nemotron_3' and exclusive[-1][2] == 'nemotron_6'
    assert exclusive[0][1] == pytest.approx(50 * stride)
    # Residual speech is given to a kept speaker, never dropped.
    covered = sum(b - a for a, b, _ in exclusive)
    assert covered == pytest.approx(100 * stride)


def test_nemotron_speaker_limit_keeps_most_active():
    stride = .08
    probs = np.zeros((300, 8), dtype=np.float32)
    probs[0:150, 0] = .9
    probs[150:200, 1] = .9
    probs[200:300, 4] = .9
    assert speaker_columns(probs, stride, limit=2) == [0, 4]
    standard, exclusive = turns_from_probs(probs, stride, limit=2)
    assert {t[2] for t in exclusive} == {'nemotron_1', 'nemotron_5'}
    assert sum(b - a for a, b, _ in exclusive) == pytest.approx(300 * stride)


def test_nemotron_silence_and_empty():
    assert turns_from_probs(np.zeros((50, 8), dtype=np.float32), .08) == ([], [])
    assert turns_from_probs(np.zeros((0, 8), dtype=np.float32), .08) == ([], [])


def test_cohere_models_validate_and_route(monkeypatch):
    monkeypatch.setattr(main, '_qwen_supported', lambda: True)
    for name in main.COHERE_MODELS:
        main._validate_model_name(name, 'cohere_asr')
        assert main._backend_for_model(name, 'whisper_cpp') == 'cohere_asr'
    with pytest.raises(HTTPException):
        main._validate_model_name('small', 'cohere_asr')
    with pytest.raises(HTTPException):
        main._validate_model_name('cohere-transcribe-2', 'faster_whisper')
    monkeypatch.setattr(main, '_qwen_supported', lambda: False)
    with pytest.raises(HTTPException):
        main._validate_model_name('cohere-transcribe-2-nano', 'cohere_asr')


def test_only_pyannote_needs_token():
    assert main._diarization_needs_token('community-1')
    assert main._diarization_needs_token('3.1')
    assert main._diarization_needs_token(None)
    assert not main._diarization_needs_token('nemotron-3')


def test_catalog_lists_cohere_with_runtime_problem(monkeypatch, tmp_path):
    monkeypatch.setattr(main, 'MODELS_DIR', tmp_path)
    monkeypatch.setattr(main, '_qwen_supported', lambda: True)
    monkeypatch.setattr(main, '_mlx_runtime_problem', lambda: 'mlx-audio 0.5.6 troppo vecchio')
    items = main.list_models('cohere_asr')
    assert [i['name'] for i in items] == ['cohere-transcribe-2', 'cohere-transcribe-2-nano']
    assert all(not i['downloaded'] and i['runtime_problem'] for i in items)
    snap = tmp_path / 'models--CohereLabs--cohere-transcribe-2.0-nano' / 'snapshots' / 'abc'
    snap.mkdir(parents=True)
    for name in ('config.json', 'tokenizer.json'):
        (snap / name).write_text('{}')
    (snap / 'model.safetensors').write_bytes(b'x' * 10)
    items = {i['name']: i for i in main.list_models('cohere_asr')}
    assert items['cohere-transcribe-2-nano']['downloaded']
    assert not items['cohere-transcribe-2']['downloaded']


def test_runtime_version_check(monkeypatch, tmp_path):
    monkeypatch.setattr(main, 'BASE_DIR', tmp_path)
    assert 'assente' in main._mlx_runtime_problem()
    site = tmp_path / '.venv-qwen' / 'lib' / 'python3.12' / 'site-packages'
    (site / 'mlx_audio-0.5.6.dist-info').mkdir(parents=True)
    assert '0.5.6' in main._mlx_runtime_problem()
    (site / 'mlx_audio-0.5.6.dist-info').rmdir()
    (site / 'mlx_audio-0.6.10.dist-info').mkdir()
    assert main._mlx_runtime_problem() is None


def test_nemotron_uses_mlx_python_and_skips_token(monkeypatch, tmp_path):
    job_id = 'job_nemotron'
    monkeypatch.setattr(main, 'UPLOAD_DIR', tmp_path)
    monkeypatch.setattr(main, '_mlx_runtime_problem', lambda: None)
    monkeypatch.setattr(main, '_ensure_nemotron_model', lambda: tmp_path / 'snap')
    monkeypatch.setattr(main, '_mlx_snapshot', lambda *a, **k: tmp_path / 'snap')
    main.jobs[job_id] = {'metrics': {}}
    seen = {}

    class Proc:
        pid = 1
        returncode = 0
        def __init__(self, cmd, **kwargs):
            seen['cmd'] = cmd
            request = json.loads(Path(cmd[cmd.index('--input') + 1]).read_text())
            seen['request'] = request
            Path(cmd[cmd.index('--output') + 1]).write_text(json.dumps(
                {'ok': True, 'segments': [{'text': 'x', 'speaker': 'Speaker 1'}], 'turns': {'device': 'mlx', 'model': 'n'}}))
        def poll(self): return 0

    monkeypatch.setattr(main.subprocess, 'Popen', Proc)
    try:
        segments = main._run_diarization_worker(job_id, str(tmp_path / 'a.wav'), [], '', None, 'nemotron-3')
    finally:
        main.jobs.pop(job_id, None)
    assert segments[0]['speaker'] == 'Speaker 1'
    assert seen['cmd'][0].endswith('.venv-qwen/bin/python')
    assert seen['request']['nemotron_model_path'] == str(tmp_path / 'snap')
