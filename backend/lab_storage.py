"""Bound atomic Lab JSON writes, including temporary replacement bytes."""
import json
from pathlib import Path
from backend.storage import atomic_json as write_json


def atomic_json(path,value,root=None):
    path=Path(path)
    # Public application storage remains unaffected. Lab fixture roots may be explicit.
    root=Path(root) if root else next((p for p in path.resolve().parents if p.name=='lab-data'),None)
    if root is None: return write_json(path,value)
    from backend.lab_download import DiskBudget
    from backend.lab_sources import exclusive
    size=len(json.dumps(value,ensure_ascii=False,allow_nan=False).encode())
    with exclusive(root,'disk-json'):
        # Atomic replacement temporarily holds both old and new bytes.
        DiskBudget(root).reserve(size)
        write_json(path,value)
