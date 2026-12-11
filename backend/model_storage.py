"""Modelli scaricati: elenco con spazio occupato ed eliminazione.

Copre la cache dell'app (models_cache) e, nella cache HuggingFace di sistema,
solo i modelli pyannote usati dalla diarizzazione: gli altri modelli in quella
cache appartengono ad altri programmi e non vengono mai mostrati.
"""
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# repo HuggingFace -> (etichetta, categoria, usato dall'app)
KNOWN_REPOS: Dict[str, Tuple[str, str, bool]] = {
    "Systran/faster-whisper-tiny": ("Whisper tiny (faster-whisper)", "Trascrizione", True),
    "Systran/faster-whisper-base": ("Whisper base (faster-whisper)", "Trascrizione", True),
    "Systran/faster-whisper-small": ("Whisper small (faster-whisper)", "Trascrizione", True),
    "Systran/faster-whisper-medium": ("Whisper medium (faster-whisper)", "Trascrizione", True),
    "Systran/faster-whisper-large-v2": ("Whisper large-v2 (faster-whisper)", "Trascrizione", True),
    "Systran/faster-whisper-large-v3": ("Whisper large-v3 (faster-whisper)", "Trascrizione", True),
    "deepdml/faster-whisper-large-v3-turbo-ct2": ("Whisper large-v3-turbo (faster-whisper)", "Trascrizione", True),
    "mobiuslabsgmbh/faster-whisper-large-v3-turbo": (
        "Whisper large-v3-turbo (faster-whisper, vecchia copia)", "Trascrizione", False),
    "mlx-community/Qwen3-ASR-1.7B-8bit": ("Qwen3-ASR 1.7B (MLX)", "Trascrizione", True),
    "mlx-community/Qwen3-ForcedAligner-0.6B-8bit": ("Qwen3 ForcedAligner (tempi parola Qwen)", "Trascrizione", True),
    "CohereLabs/cohere-transcribe-2.0": ("Cohere Transcribe 2 (2B, MLX)", "Trascrizione", True),
    "CohereLabs/cohere-transcribe-2.0-nano": ("Cohere Transcribe 2 Nano (450M, MLX)", "Trascrizione", True),
    "mlx-community/Nemotron-3-Diarization": ("NVIDIA Nemotron 3 (MLX)", "Diarizzazione", True),
    "pyannote/speaker-diarization-community-1": ("pyannote Community-1", "Diarizzazione", True),
    "pyannote/speaker-diarization-3.1": ("pyannote 3.1", "Diarizzazione", True),
    "pyannote/segmentation-3.0": ("pyannote segmentation 3.0 (serve a 3.1)", "Diarizzazione", True),
    "pyannote/wespeaker-voxceleb-resnet34-LM": ("pyannote wespeaker (serve a 3.1)", "Diarizzazione", True),
}

WHISPER_CPP_LABELS = {
    "ggml-silero-v6.2.0.bin": ("VAD Silero (solo script qualità)", "Trascrizione", False),
}

OTHER_DIRS = {
    "nemotron-3": ("Nemotron 3 runtime nemo-speech (vecchia integrazione)", "Diarizzazione", False),
    "lab": ("Modelli del Lab (laya-multilingual)", "Altro", False),
}


def dir_size(path: Path) -> int:
    """Byte reali su disco: i symlink degli snapshot HF non vengono contati due volte."""
    if path.is_symlink():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            file = Path(root) / name
            if not file.is_symlink():
                try:
                    total += file.stat().st_size
                except OSError:
                    pass
    return total


def _repo_from_cache_name(name: str) -> Optional[str]:
    if not name.startswith("models--"):
        return None
    return name[len("models--"):].replace("--", "/", 1)


def _entry(entry_id: str, path: Path, label: str, category: str, used: bool, location: str) -> dict:
    return {"id": entry_id, "label": label, "category": category, "used_by_app": used,
            "location": location, "path": str(path), "size_bytes": dir_size(path)}


def list_entries(models_dir: Path, hf_hub_dir: Optional[Path]) -> List[dict]:
    entries: List[dict] = []
    if models_dir.exists():
        for item in sorted(models_dir.iterdir()):
            if item.name.startswith(".") or item.is_symlink():
                continue
            repo = _repo_from_cache_name(item.name)
            if repo and item.is_dir():
                label, category, used = KNOWN_REPOS.get(repo, (repo, "Altro", False))
                entries.append(_entry("app:" + item.name, item, label, category, used, "app"))
            elif item.name == "whisper.cpp" and item.is_dir():
                for model in sorted(item.iterdir()):
                    if not model.is_file() or model.is_symlink() or model.name.startswith("."):
                        continue
                    default_label = model.stem.removeprefix("ggml-") + " (whisper.cpp)"
                    label, category, used = WHISPER_CPP_LABELS.get(
                        model.name, ("Whisper " + default_label, "Trascrizione", True))
                    entries.append(_entry("app:whisper.cpp/" + model.name, model, label, category, used, "app"))
            elif item.is_dir():
                label, category, used = OTHER_DIRS.get(item.name, (item.name, "Altro", False))
                entries.append(_entry("app:" + item.name, item, label, category, used, "app"))
    if hf_hub_dir and hf_hub_dir.exists():
        for item in sorted(hf_hub_dir.glob("models--pyannote--*")):
            if item.is_dir() and not item.is_symlink():
                repo = _repo_from_cache_name(item.name)
                label, category, used = KNOWN_REPOS.get(repo, (repo, "Diarizzazione", True))
                entries.append(_entry("hf:" + item.name, item, label, category, used, "huggingface"))
    return entries


def delete_entry(entry_id: str, models_dir: Path, hf_hub_dir: Optional[Path]) -> dict:
    """Elimina solo una voce presente nell'elenco: nessun percorso arriva dal client."""
    entry = next((e for e in list_entries(models_dir, hf_hub_dir) if e["id"] == entry_id), None)
    if entry is None:
        raise KeyError(entry_id)
    path = Path(entry["path"])
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    if entry_id.startswith("app:models--"):
        shutil.rmtree(models_dir / ".locks" / path.name, ignore_errors=True)
    return entry
