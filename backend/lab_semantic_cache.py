"""Sealed raw predictions. Gold and acceptance policy never enter inference/cache input."""
import copy
from contextlib import nullcontext
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from backend.refinement import Resolution, SpeakerRefiner, RefinementConfig, detect
from backend.storage import digest_file
from backend.lab_storage import atomic_json


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def raw_request(evidence, identity):
    from backend.lab_models import semantic_state
    return {'identity':identity,'state':semantic_state(evidence),'candidates':evidence.candidates,
            'segment_id':evidence.segment['id']}


def seal(path, value):
    from backend.lab_download import DiskBudget
    path=Path(path)
    if path.exists(): raise ValueError('Semantic cache immutable; refusing overwrite')
    DiskBudget(path.parents[2]).reserve(len(json.dumps(value).encode())+512)
    atomic_json(path,value)
    atomic_json(path.with_suffix('.seal.json'),{'sha256':digest_file(path)})


def read(path, key):
    path=Path(path)
    if digest_file(path)!=json.loads(path.with_suffix('.seal.json').read_text())['sha256']:
        raise ValueError('Semantic cache modified')
    value=json.loads(path.read_text())
    if value['key']!=key: raise ValueError('Semantic cache identity mismatch')
    return value


def predictions(segments, turns, parameters, refiner, identity, root=None, cache_only=False):
    """Predict every trigger once; accepted acoustic cases are intentionally included."""
    result=[]
    config=RefinementConfig(**parameters)
    origin=fingerprint({'segments':segments,'turns':turns})
    try:
        for evidence in detect(segments,turns,config):
            incoming={'origin':origin,**raw_request(evidence,identity)}
            key=fingerprint(incoming)
            path=Path(root)/'semantic-cache'/key[:2]/(key+'.json') if root else None
            from backend.lab_sources import exclusive
            with exclusive(Path(root),'semantic-'+key) if root else nullcontext():
                cached=bool(path and path.exists())
                if cached: item=read(path,key)
                else:
                    start=time.monotonic()
                    loaded_before=bool(getattr(refiner,'model',None))
                    try:
                        if cache_only: raise ValueError('Raw semantic cache missing; inference forbidden in score-only sweep')
                        resolution=refiner.resolve(evidence)
                        if not isinstance(resolution,Resolution): raise ValueError('Invalid semantic resolution')
                        if resolution.reason=='invalid_or_missing_scores' or (not resolution.scores and resolution.reason not in ('model_unavailable','adapter_pending','refiner_failed')):
                            raise ValueError('Semantic scores missing/invalid')
                        encoded=asdict(resolution)
                        fingerprint(encoded)  # Reject NaN/infinity before sealing.
                        if resolution.speaker not in [*evidence.candidates,'UNKNOWN'] or set(resolution.scores)-set(evidence.candidates)-{'UNKNOWN'}: raise ValueError('Unexpected candidate')
                        if not 0<=resolution.confidence<=1 or any(not 0<=v<=1 for v in resolution.scores.values()): raise ValueError('Invalid scores')
                    except Exception as exc:
                        encoded=asdict(Resolution(refiner=refiner.name,reason='refiner_failed',metadata={'error':str(exc)[:500]}))
                    elapsed=time.monotonic()-start
                    load_seconds=0. if loaded_before else getattr(refiner,'model_info',{}).get('load_seconds',0.)
                    item={'key':key,'input':incoming,'resolution':encoded,'inference_seconds':elapsed,
                          'model_load_seconds':load_seconds,'predict_seconds':max(0.,elapsed-load_seconds),
                          'model_info':copy.deepcopy(getattr(refiner,'model_info',{}))}
                    # Failures remain explicit but are not sealed as valid reusable predictions.
                    if path and encoded['reason'] not in ('refiner_failed','model_unavailable','adapter_pending'): seal(path,item)
            result.append({**item,'cache_hit':cached,'segment_id':evidence.segment['id'],
                           'temporal_support':evidence.temporal,'original_speaker':evidence.segment.get('speaker')})
    finally: refiner.close()
    return result


class RawResolver(SpeakerRefiner):
    name='laya_multilingual'
    def __init__(self, items): self.items={i['segment_id']:i for i in items}
    def resolve(self,evidence):
        item=self.items.get(evidence.segment['id'])
        if item is None: return Resolution(refiner=self.name,reason='refiner_failed',metadata={'error':'Missing raw prediction'})
        return Resolution(**copy.deepcopy(item['resolution']))
