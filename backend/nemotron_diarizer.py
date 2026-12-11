"""NVIDIA Nemotron 3 Diarization through mlx-audio (runs in .venv-qwen).

The model gives, every frame (80 ms), an independent probability for each of up
to 8 speakers. Turns with overlap ("standard") and one-speaker-per-frame turns
("exclusive") are derived here, in the format used by pyannote turns, so the
application's speaker assignment stays the same.
"""
import time

THRESHOLD = 0.5
MIN_SPEAKER_SECONDS = 1.0
MAX_SPEAKERS = 8
REPO_ID = 'mlx-community/Nemotron-3-Diarization'


def _runs(mask):
    import numpy as np
    padded = np.r_[False, mask, False].astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2], edges[1::2]))


def speaker_columns(probs, stride, threshold=THRESHOLD, min_seconds=MIN_SPEAKER_SECONDS, limit=None):
    """Columns of real speakers (at least min_seconds active), most active first, at most limit."""
    seconds = (probs >= threshold).sum(axis=0) * stride
    columns = sorted((k for k in range(probs.shape[1]) if seconds[k] >= min_seconds),
                     key=lambda k: (-seconds[k], k))
    return columns[:limit] if limit else columns


def turns_from_probs(probs, stride, threshold=THRESHOLD, limit=None):
    """(standard, exclusive) turns as (start, end, label) lists.

    Speech of a dropped speaker (residual or beyond limit) is given, in exclusive
    turns, to the most probable kept speaker, so no speech is left unassigned.
    """
    import numpy as np
    if probs.ndim != 2 or not len(probs):
        return [], []
    columns = speaker_columns(probs, stride, threshold, limit=limit)
    if not columns:
        return [], []
    columns = sorted(columns)  # stable labels in order of model slot
    names = [f'nemotron_{k + 1}' for k in columns]
    kept = probs[:, columns]
    standard = []
    for index, name in enumerate(names):
        for a, b in _runs(kept[:, index] >= threshold):
            standard.append((round(a * stride, 3), round(b * stride, 3), name))
    speech = (probs >= threshold).any(axis=1)
    labels = np.where(speech, kept.argmax(axis=1), -1)
    exclusive = []
    change = np.flatnonzero(np.diff(labels)) + 1
    for a, b in zip(np.r_[0, change], np.r_[change, len(labels)]):
        if labels[a] >= 0:
            exclusive.append((round(a * stride, 3), round(b * stride, 3), names[labels[a]]))
    return sorted(standard), exclusive


def infer_turns(audio_path, model_path, expected_speakers=None, max_speakers=None, progress=None):
    import mlx.core as mx
    import numpy as np
    from mlx_audio.vad import load
    from backend.cohere_worker import read_samples, SAMPLE_RATE

    started = time.monotonic()
    if progress:
        progress.report('loading')
    model = load(model_path)
    model.set_dtype(mx.float32)  # bfloat16 saturates overlapping speakers to ties
    load_seconds = time.monotonic() - started
    if progress:
        progress.report('segmentation')
    samples = read_samples(audio_path)
    output = model.generate(samples, sample_rate=SAMPLE_RATE, threshold=THRESHOLD)
    processor = getattr(model, '_processor_config', None)
    hop = getattr(processor, 'hop_length', 160)
    stride = hop * model.config.output_subsampling_factor / SAMPLE_RATE
    probs = np.array(output.speaker_probs.astype(mx.float32))
    if probs.ndim == 3:
        probs = probs[0]
    limit = expected_speakers or max_speakers
    standard, exclusive = turns_from_probs(probs, stride, limit=min(limit, MAX_SPEAKERS) if limit else None)
    return {'standard': standard, 'exclusive': exclusive, 'model': REPO_ID, 'device': 'mlx',
            'load_seconds': load_seconds, 'inference_seconds': time.monotonic() - started - load_seconds,
            'frame_seconds': stride, 'raw_speakers': int(probs.shape[1]) if probs.ndim == 2 else 0}
