"""Optional semantic environment; no FastAPI, ASR or diarization model imports."""
import json
import os
import sys
from pathlib import Path
from backend.lab_storage import atomic_json
from backend.refinement import RefinementConfig, labeled_turns, refine
from backend.lab_models import LayaSpeakerRefiner, GLiNERSpeakerRefiner


def process(request):
    from backend.lab_models import semantic_identity
    from backend.lab_semantic_cache import predictions, RawResolver
    config=RefinementConfig(**request['parameters'])
    turns,_=labeled_turns(request['turns'])
    refiner=LayaSpeakerRefiner() if request['model']=='laya' else GLiNERSpeakerRefiner()
    items=predictions(request['segments'],turns,request['parameters'],refiner,
                      {**semantic_identity(request['model']),'audio_sha256':request.get('audio_sha256'),
                       'realization':request.get('cache_scope')},request.get('cache_root'),request.get('cache_only',False))
    segments,decisions=refine(request['segments'],turns,RawResolver(items),config,
                              prior=request.get('prior',[]),semantic=True)
    return {'segments':segments,'decisions':decisions,'raw_predictions':items,
            'model_info':next((i['model_info'] for i in items if i.get('model_info')),{}),
            'original_inference_seconds':sum(i['inference_seconds'] for i in items),
            'original_load_seconds':sum(i.get('model_load_seconds',0.) for i in items),
            'original_predict_seconds':sum(i.get('predict_seconds',i['inference_seconds']) for i in items),
            'new_inference_seconds':sum(i['inference_seconds'] for i in items if not i['cache_hit'])}

if __name__ == '__main__':
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_TF='0', HF_HUB_DISABLE_TELEMETRY='1')
    request = json.loads(Path(sys.argv[1]).read_text())
    atomic_json(sys.argv[2], process(request))
