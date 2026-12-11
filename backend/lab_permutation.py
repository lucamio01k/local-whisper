"""Label invariance audit in an isolated semantic worker, never ensemble/correction."""
import copy
import resource
import sys
import time
from backend.refinement import Evidence, RefinementConfig, accepted


def compare(item,refiner,parameters=None):
    config=RefinementConfig(**(parameters or {})); incoming=item['input']
    candidates=incoming['candidates']; state=incoming['state']
    if len(candidates)<2: return []
    results=[]
    for perm,order in ((candidates[1:]+candidates[:1],False),(list(reversed(candidates)),True)):
        mapping=dict(zip(candidates,perm)); inverse={v:k for k,v in mapping.items()}
        def turn(t): return {**t,'speaker':mapping.get(t.get('speaker'),t.get('speaker'))}
        e=Evidence({'id':item['segment_id'],'text':state['current']['text']},
                   [mapping[c] for c in candidates], [turn(t) for t in state['previous']], [turn(t) for t in state['next']],
                   {mapping.get(k,k):v for k,v in item.get('temporal_support',{}).items()},[])
        if order: e.candidates.reverse()
        result=refiner.resolve(e)
        if result.reason in ('refiner_failed','model_unavailable','adapter_pending'):
            results.append({'segment_id':item['segment_id'],'status':'unavailable','reason':result.reason})
            continue
        choice=inverse.get(result.speaker,result.speaker)
        original=item['resolution']
        from backend.refinement import Resolution
        base=Evidence({'id':item['segment_id']},candidates,[],[],item.get('temporal_support',{}),[])
        old_accept=accepted(Resolution(**original),base,config,True)[0]
        new_accept=accepted(result,e,config,True)[0]
        scores={inverse.get(k,k):v for k,v in result.scores.items()}
        results.append({'segment_id':item['segment_id'],'status':'done','mapping':mapping,'candidate_order_reversed':order,
                        'original':original['speaker'],'restored_proposal':choice,
                        'changed_proposal':choice!=original['speaker'],'changed_acceptance':old_accept!=new_accept,
                        'maximum_score_delta':max((abs(scores.get(k,0)-v) for k,v in original['scores'].items()),default=None)})
    return results


def worker(spec):
    from backend.lab_models import LayaSpeakerRefiner
    start=time.monotonic(); refiner=LayaSpeakerRefiner(); rows=[]
    try:
        for item in spec['items']: rows.extend(compare(item,refiner,spec.get('parameters')))
    finally: refiner.close()
    seconds=time.monotonic()-start; peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {'status':'degraded' if any(r['status']!='done' for r in rows) else 'done','rows':rows,'note':'Diagnostic only; no averaged predictions or automatic promotion',
            'selected_triggers':len(spec['items']),'evaluable_triggers':sum(len(i['input']['candidates'])>=2 for i in spec['items']),
            'performance':{'total_seconds':seconds,'refiner_seconds':seconds,'rtf':None,'peak_ram_bytes':peak if sys.platform=='darwin' else peak*1024}}


def supervise_permutations(items,directory,context,job,deadline):
    from backend import lab
    return lab.supervise({'operation':'permutations','items':copy.deepcopy(items),'deadline':deadline,
                         'resources':{'threads':2,'rss_gib':8}},directory,context,job)


if __name__ == '__main__':
    import argparse
    import json
    import os
    import traceback
    from pathlib import Path
    from backend.lab_storage import atomic_json
    parser=argparse.ArgumentParser();parser.add_argument('--input',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_TF='0',LOCAL_WHISPER_LAB_THREADS='2',VECLIB_MAXIMUM_THREADS='2')
    try: atomic_json(args.output,worker(json.loads(Path(args.input).read_text())))
    except Exception as exc:
        atomic_json(args.output,{'status':'error','error':str(exc)});traceback.print_exc();sys.exit(1)
