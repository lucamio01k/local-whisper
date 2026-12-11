"""One-job Cohere Transcribe 2 MLX process; writes the existing segment format.

Runs in .venv-qwen (mlx-audio). Never imports FastAPI or application history.
Audio is cut here, at the quietest point near each 35 s boundary, so progress
can be reported per chunk and MLX memory stays bounded.
"""
import gc
import json
import re
import sys
import time
import traceback
import wave
from pathlib import Path

from backend.storage import atomic_json

SAMPLE_RATE = 16000
MAX_CHUNK_SECONDS = 35.0
SEARCH_SECONDS = 5.0
WINDOW_SECONDS = 0.1
MAX_CHUNK_TOKENS = 1024
MEMORY_LIMIT_BYTES = 6 * 1024**3
STEP_TIMEOUT_SECONDS = 300
CACHE_LIMIT_BYTES = 512 * 1024**2
# Model card list. Other languages go to automatic selection.
LANGUAGES = {'ar', 'de', 'el', 'en', 'es', 'fr', 'it', 'ja', 'ko', 'nl', 'pl', 'pt', 'vi', 'zh'}
SENTENCE_END = re.compile(r"[.?!…]['\"”»)]*$")
MAX_SEGMENT_SECONDS = 30.0


def read_samples(path):
    import numpy as np
    with wave.open(str(path), 'rb') as reader:
        if reader.getframerate() != SAMPLE_RATE or reader.getnchannels() != 1 or reader.getsampwidth() != 2:
            raise RuntimeError('Audio normalizzato atteso: WAV mono 16 kHz PCM 16 bit')
        frames = reader.readframes(reader.getnframes())
    return np.frombuffer(frames, dtype='<i2').astype(np.float32) / 32768.0


def plan_chunks(samples, max_len=MAX_CHUNK_SECONDS, search=SEARCH_SECONDS, window=WINDOW_SECONDS,
                rate=SAMPLE_RATE):
    """(start, end) in seconds covering the audio, cut at the quietest window near each limit."""
    import numpy as np
    duration = len(samples) / rate
    chunks, pos = [], 0.0
    win = max(1, int(window * rate))
    while duration - pos > max_len:
        hi = pos + max_len
        lo = hi - search
        a, b = int(lo * rate), int(hi * rate)
        usable = (b - a) - (b - a) % win
        cut = hi
        if usable >= win:
            energy = (samples[a:a + usable].reshape(-1, win) ** 2).mean(axis=1)
            cut = lo + (int(np.argmin(energy)) + 0.5) * window
        chunks.append((pos, cut))
        pos = cut
    if duration > pos:
        chunks.append((pos, duration))
    return chunks


def words_to_segments(words, max_seconds=MAX_SEGMENT_SECONDS):
    """Sentence-sized segments. Text is the words joined by spaces, so word-level
    speaker assignment can verify the text/word contract."""
    segments, current = [], []
    for word in words:
        current.append(word)
        if SENTENCE_END.search(word['word']) or current[-1]['end'] - current[0]['start'] >= max_seconds:
            segments.append(current)
            current = []
    if current:
        segments.append(current)
    return [dict(start=seg[0]['start'], end=seg[-1]['end'], text=' '.join(w['word'] for w in seg),
                 speaker=None, words=seg) for seg in segments]


def chunk_words(result, offset, chunk_end):
    words = []
    for segment in getattr(result, 'segments', None) or []:
        for item in segment.get('words') or []:
            text = (item.get('word') or '').strip()
            if not text:
                continue
            start = offset + float(item['start'])
            end = min(chunk_end, offset + float(item['end']))
            words.append(dict(word=text, start=round(start, 3), end=round(max(start, end), 3),
                              alignment='cohere_ctc'))
    return words


def fallback_segment(result, start, end):
    text = (getattr(result, 'text', '') or '').strip()
    return [dict(start=start, end=end, text=text, speaker=None, words=[])] if text else []


def _report(output, end, duration, message, **details):
    atomic_json(str(output) + '.progress', dict(end=end, duration=duration, message=message, **details))
    print(f'[Cohere] {message}', flush=True)


def run(request, output):
    import mlx.core as mx
    from mlx_audio.stt import load

    started = time.monotonic()
    duration_hint = request.get('duration') or 0
    _report(output, 0, duration_hint, 'Caricamento Cohere Transcribe 2…', phase='loading')
    model = load(request['model_path'])
    if hasattr(mx, 'set_cache_limit'):
        mx.set_cache_limit(CACHE_LIMIT_BYTES)
    loaded = time.monotonic()
    samples = read_samples(request['audio'])
    duration = len(samples) / SAMPLE_RATE
    language = request.get('language')
    language = language if language in LANGUAGES else 'auto'
    mode = request.get('transcript_mode') or 'verbatim'
    segments, words_total, chunk_times = [], 0, []
    chunks = plan_chunks(samples)
    for index, (start, end) in enumerate(chunks, 1):
        chunk_started = time.monotonic()
        clip = samples[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]
        result = model.generate(clip, language=language, transcript_mode=mode, word_timestamps=True,
                                sample_rate=SAMPLE_RATE, max_tokens=MAX_CHUNK_TOKENS)
        words = chunk_words(result, start, end)
        if words:
            segments.extend(words_to_segments(words))
            words_total += len(words)
        else:
            segments.extend(fallback_segment(result, start, end))
        del result
        gc.collect()
        mx.clear_cache()
        chunk_times.append(time.monotonic() - chunk_started)
        speed = end / max(sum(chunk_times), 1e-6)
        _report(output, end, duration, f'Trascritto {end:.1f}s / {duration:.1f}s', phase='asr',
                chunk=index, chunks=len(chunks),
                eta_seconds=round((duration - end) / speed) if speed > 0 else None)
    for number, segment in enumerate(segments, 1):
        segment['id'] = number
    finished = time.monotonic()
    return dict(ok=True, segments=segments, language=None if language == 'auto' else language,
                metrics={'model_load_seconds': round(loaded - started, 3),
                         'asr_seconds': round(finished - loaded, 3),
                         'alignment_seconds': None, 'alignment_included_in_asr': True,
                         'cohere_chunks': len(chunks), 'cohere_words': words_total,
                         'cohere_transcript_mode': mode,
                         'cohere_language_requested': language})


if __name__ == '__main__':
    try:
        atomic_json(sys.argv[2], run(json.loads(Path(sys.argv[1]).read_text()), sys.argv[2]))
    except Exception as exc:
        traceback.print_exc()
        atomic_json(sys.argv[2], {'ok': False, 'error': str(exc)})
        raise SystemExit(1)
