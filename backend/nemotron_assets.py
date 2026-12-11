"""Explicit, bounded installation of pinned official native diarization assets."""
import json
import os
import tarfile
from pathlib import Path
from backend.storage import atomic_json, digest_file

ROOT = Path(__file__).resolve().parent.parent
HOME_DIR = ROOT / 'models_cache' / 'nemotron-3'
VERSION = '0.2.0'
REVISION = 'f667ed73aee57d40cc39428eb768b4fd87a0a29e'
ARCHIVE = 'nemo-speech-0.2.0-macos-aarch64-metal.tar.gz'
ARCHIVE_SHA = '5cb02ba7c04f0b5585ce5cde9c830be5f0b7dfb4c83083c500109c381b4f2da9'
MODEL = 'Nemotron-3-Diarization.q8_0.gguf'
MODEL_SHA = '08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1'
MODEL_BYTES = 107012128


def paths():
    receipt = HOME_DIR / 'installed.json'
    data = json.loads(receipt.read_text()) if receipt.exists() else {}
    return Path(data.get('binary', HOME_DIR/'missing-runtime')), HOME_DIR/MODEL


def availability(verify=False):
    binary, model = paths()
    okay = binary.is_file() and os.access(binary, os.X_OK) and model.is_file()
    reason = None if okay else 'Runtime/checkpoint Nemotron locale assente; eseguire setup_nemotron.sh'
    if okay and verify and (digest_file(model) != MODEL_SHA or model.stat().st_size != MODEL_BYTES):
        okay, reason = False, 'Hash/dimensione checkpoint Nemotron non valido'
    receipt = HOME_DIR/'installed.json'
    data = json.loads(receipt.read_text()) if receipt.exists() else {}
    if okay and verify and digest_file(binary) != data.get('binary_sha256'):
        okay, reason = False, 'Hash runtime Nemotron non valido'
    return {'available':okay,'reason':reason,'binary':str(binary),'model_path':str(model),
            'model':'nvidia/Nemotron-3-Diarization','revision':REVISION,'model_sha256':MODEL_SHA,
            'runtime_version':VERSION,'runtime_archive_sha256':ARCHIVE_SHA,'quantization':'Q8_0',
            'preset':'v3-offline','postprocessing':'published runtime defaults; no tuning',
            'binary_sha256':data.get('binary_sha256')}


def safe_extract(archive, destination, budget):
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        budget.reserve(sum(m.size for m in tar.getmembers() if m.isfile()))
        tar.extractall(destination, filter='data')


def install():
    import platform
    from backend.lab_download import DiskBudget, download
    if (platform.system(),platform.machine()) != ('Darwin','arm64'):
        raise RuntimeError('Archivio fissato per macOS Apple Silicon; nessuna compilazione automatica')
    HOME_DIR.mkdir(parents=True,exist_ok=True)
    budget=DiskBudget(HOME_DIR,1_000_000_000)
    base='https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v'+VERSION+'/'
    checksum=download(base+ARCHIVE+'.sha256',HOME_DIR/(ARCHIVE+'.sha256'),budget,4096)
    if checksum.read_text().split()[0] != ARCHIVE_SHA: raise ValueError('Checksum release diverso dal manifest fissato')
    archive=download(base+ARCHIVE,HOME_DIR/ARCHIVE,budget,6_000_000)
    if digest_file(archive)!=ARCHIVE_SHA: raise ValueError('Archivio runtime corrotto')
    runtime=HOME_DIR/('runtime-'+VERSION)
    if not list(runtime.glob('**/bin/nemo-speech')): safe_extract(archive,runtime,budget)
    binaries=list(runtime.glob('**/bin/nemo-speech'))
    if len(binaries)!=1: raise ValueError('Archivio senza singolo binario nemo-speech')
    model=download('https://huggingface.co/nvidia/Nemotron-3-Diarization/resolve/'+REVISION+'/'+MODEL,
                   HOME_DIR/MODEL,budget,MODEL_BYTES)
    if model.stat().st_size!=MODEL_BYTES or digest_file(model)!=MODEL_SHA: raise ValueError('Checkpoint Nemotron corrotto')
    atomic_json(HOME_DIR/'installed.json',{'binary':str(binaries[0]),'binary_sha256':digest_file(binaries[0]),
                'archive_sha256':ARCHIVE_SHA,'version':VERSION,'model_sha256':MODEL_SHA,'revision':REVISION})
    return availability(True)


if __name__=='__main__':
    print(json.dumps(install(),indent=2))
