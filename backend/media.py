"""Shared media allowlist; actual codec decoding is handled by FFmpeg."""
import json
from pathlib import Path

FORMATS = json.loads((Path(__file__).resolve().parent.parent / 'shared' / 'media-formats.json').read_text())
SUPPORTED_MEDIA_SUFFIXES = tuple(FORMATS['audio'] + FORMATS['video'])
ALLOWED_AUDIO_SUFFIXES = frozenset(SUPPORTED_MEDIA_SUFFIXES)
BROWSER_NATIVE_SUFFIXES = frozenset(FORMATS['browser_native'])
