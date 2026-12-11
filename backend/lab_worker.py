"""One Lab variant per process; all model memory released on process exit."""
import argparse
import json
import os
import resource
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from backend.lab_storage import atomic_json


def semantic_pass(segments, turns, parameters, prior, model, context, cache_root=None, cache_only=False, audio_sha256=None, cache_scope=None):
    from backend.lab_models import semantic_python, UnavailableSpeakerRefiner
    from backend.refinement import RefinementConfig, labeled_turns, refine
    process = None
    with tempfile.TemporaryDirectory(prefix='local-whisper-semantic-') as folder:
        incoming, outgoing = Path(folder)/'input.json', Path(folder)/'output.json'
        atomic_json(incoming, {'segments': segments, 'turns': turns, 'parameters': parameters,
                              'prior': prior, 'model': model, 'cache_root':cache_root,'cache_only':cache_only,
                              'audio_sha256':audio_sha256,'cache_scope':cache_scope})
        env = {k: v for k, v in os.environ.items() if k != 'HF_TOKEN'}
        try:
            process = subprocess.Popen([semantic_python(), '-m', 'backend.lab_semantic_worker', str(incoming), str(outgoing)],
                                       env=env, start_new_session=(os.name == 'posix'))
            context.job_processes['lab-semantic'] = process
            process.wait(timeout=600)
            if process.returncode or not outgoing.exists(): raise RuntimeError('Semantic worker failed')
            return json.loads(outgoing.read_text()), None
        except Exception as exc:
            error = f'Semantic worker fallback: {exc}'
            labeled, _ = labeled_turns(turns)
            name = 'laya_multilingual' if model == 'laya' else 'gliner_multilingual_decide'
            final, decisions = refine(segments, labeled, UnavailableSpeakerRefiner(name, error),
                                      RefinementConfig(**parameters), prior=prior, semantic=True)
            return {'segments': final, 'decisions': decisions, 'model_info': {}}, error
        finally:
            if process is not None and process.poll() is None:
                context._terminate_process(process)
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    context._terminate_process(process, force=True)
                    process.wait(timeout=3)
            context.job_processes.pop('lab-semantic', None)


def run(spec):
    threads = str(spec.get('resources', {}).get('threads', 2))
    os.environ.update(LOCAL_WHISPER_LAB_WORKER='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      HF_HUB_DISABLE_TELEMETRY='1', OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
                      LOCAL_WHISPER_LAB_THREADS=threads, VECLIB_MAXIMUM_THREADS=threads)
    if spec.get('operation')=='replay_audit':
        from backend.lab_replay_audit import worker
        return worker(spec)
    from backend import main
    from backend.runner import run_file
    from backend.lab_metrics import evaluate
    from backend.lab_dataset import load_dataset
    def stop(_sig, _frame):
        for process in list(main.job_processes.values()):
            main._terminate_process(process)
            try: process.wait(timeout=5)
            except Exception: main._terminate_process(process, force=True)
        raise SystemExit(130)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if spec.get('operation')=='permutations':
        from backend.lab_permutation import worker
        return worker(spec)
    dataset, audio, reference = load_dataset(Path(spec['root']), spec['dataset_id'])
    if spec.get('operation')=='diarizer_turns':
        from backend.lab_diarization import worker
        return worker(spec,audio)
    if spec.get('operation')=='shared_turns':
        from backend.lab_asr_worker import prepare_turns
        return prepare_turns(spec,audio,main)
    variant = spec['variant']
    from backend.diarizers import ensure_ready
    ensure_ready(spec['pipeline']['diarization_model'])
    if spec.get('snapshot'):
        return replay(spec, dataset, reference, main)
    request = {**spec['pipeline'], 'audio_path': str(audio), 'hf_token': os.environ.get('HF_TOKEN', ''), 'lab': True}
    if not request['hf_token'] and request['diarization_model']!='nemotron-3': raise RuntimeError('Baseline requires locally configured Pyannote token/weights')
    if request['diarization_model']!='nemotron-3' and (variant != 'baseline' or spec.get('prepare_snapshot')) and (not spec.get('shared_turns') or spec.get('prepare_acoustic')):
        request['lab_refinement'] = {'parameters': spec['parameters'], 'precision': request['diarization_precision']}
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='local-whisper-lab-') as work:
        if spec.get('shared_turns'):
            from backend.lab_asr_worker import prepare_asr
            result=prepare_asr(spec,request,Path(work),main)
        else:
            result = diarize_origin(spec,request,Path(work),main) if spec.get('asr_origin') else run_file(request, Path(work), lambda *args: None, main)
    if not result['diarization_ran']:
        raise RuntimeError(result.get('diarization_error') or 'Baseline diarization did not run')
    baseline = result['segments']
    turns = result['turns']
    final, decisions, status, warnings, semantic_model_info = baseline, [], 'done', [], {}
    refinement = result.get('lab_refinement')
    added = 0.
    if variant in ('acoustic','acoustic_laya','acoustic_gliner'):
        if not refinement:
            raise RuntimeError('Acoustic stage did not return evidence')
        final = refinement['segments']
        decisions = refinement['decisions']
        added = refinement.get('seconds', 0.)
        status = refinement['status']
        if refinement.get('error'): warnings.append(refinement['error'])
    semantic={}
    if variant in ('laya_temporal','acoustic_laya', 'acoustic_gliner'):
        acoustic_decisions = decisions
        semantic_started = time.monotonic()
        semantic, failure = semantic_pass(baseline, turns, spec['parameters'], acoustic_decisions if variant!='laya_temporal' else [],
                                          'gliner' if variant == 'acoustic_gliner' else 'laya', main,
                                          spec.get('root'),False,dataset.get('audio_sha256'),spec.get('semantic_cache_scope'))
        final = merge_semantic(final, semantic['segments'], semantic['decisions'])
        semantic_decisions = semantic['decisions']
        semantic_model_info = semantic.get('model_info', {})
        if failure:
            warnings.append(failure)
            status = 'degraded'
        added += time.monotonic()-semantic_started
        decisions = acoustic_decisions+semantic_decisions
        if variant == 'acoustic_gliner' or any(d['reason'] in ('refiner_failed', 'model_unavailable', 'adapter_pending') for d in semantic_decisions):
            status = 'degraded'
            warnings.append('Requested semantic model unavailable/failed; acoustic fallback, not a full semantic benchmark')
    elapsed = time.monotonic()-started
    original_asr=result.get('original_asr_seconds',0.)
    original_diarization=result.get('original_diarization_seconds',0.)
    equivalent_elapsed=elapsed+original_asr+original_diarization
    changed = any(a.get('speaker') != b.get('speaker') for a, b in zip(baseline, final))
    baseline_metrics = evaluate(reference, baseline, dataset['duration'], turns['standard'],fixed_mapping=spec.get('fixed_attribution_mapping'))
    attribution_mapping=baseline_metrics.get('attribution_speaker_mapping')
    metrics = evaluate(reference, final, dataset['duration'], turns['standard'], fixed_mapping=attribution_mapping) if changed else baseline_metrics
    fallback_peak = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    # Darwin reports bytes, Linux reports KiB. This fallback is a per-process high water mark.
    peak_bytes = max(fallback_peak if sys.platform == 'darwin' else fallback_peak*1024,
                     result.get('original_peak_ram_bytes',0))
    from backend.lab_diagnostics import audit,word_control
    asr_segments=result.get('raw_segments',[])
    return {'status': status, 'segments': final, 'baseline_segments': baseline, 'asr_segments':asr_segments,'decisions': decisions, 'warnings': warnings,
            'diagnostics':audit(reference,baseline,final,turns,spec['parameters'],attribution_mapping,decisions,semantic.get('raw_predictions')),
            'word_control':word_control(reference,asr_segments,turns,dataset['duration'],attribution_mapping),
            'timestamp_diagnostics':result.get('timestamp_diagnostics'),
            'raw_predictions':semantic.get('raw_predictions',[]),
            'semantic_model_info': semantic_model_info,
            'acoustic_observations': refinement,
            'metrics': metrics, 'baseline_speaker_mapping': attribution_mapping,
            'pipeline_metrics': result['metrics'], 'turns': turns,
            'performance': {'total_seconds': equivalent_elapsed, 'execution_seconds':elapsed,'original_asr_seconds':original_asr,
                            'original_diarization_seconds':original_diarization,
                            'rtf': equivalent_elapsed/dataset['duration'], 'refiner_seconds': added,
                            'peak_ram_bytes': peak_bytes, 'ram_method': 'max_process_high_water_rss',
                            'gpu_memory_included': False, 'cache': 'cold_model_processes; OS filesystem cache uncontrolled'}}


def merge_semantic(acoustic, semantic, decisions):
    import copy
    resolved = {d['segment_id'] for d in decisions if d['accepted']}
    proposals = {s['id']:s for s in semantic}
    return [copy.deepcopy(proposals[s['id']] if s['id'] in resolved else s) for s in acoustic]


def semantic_costs(items):
    """Equivalent standalone replay uses one load; retain original batch costs too."""
    cached=[i for i in items if i['cache_hit']]
    original=sum(i['inference_seconds'] for i in cached)
    cached_load=sum(i.get('model_load_seconds',0.) for i in cached)
    new_load=sum(i.get('model_load_seconds',0.) for i in items if not i['cache_hit'])
    standalone_load=max((i.get('model_load_seconds',0.) for i in items),default=0.)
    return {'cache_original_seconds':original,'equivalent_load_seconds':standalone_load,
            'saved_equivalent_seconds':max(0.,original-cached_load)+max(0.,standalone_load-new_load)}


def diarize_origin(spec,request,work,context):
    """Only the existing isolated diarization worker runs; Whisper is never invoked."""
    import copy
    import uuid
    from backend.lab_suite import read_snapshot
    origin=read_snapshot(spec['asr_origin'],spec['asr_key'])
    if not origin.get('asr_segments'): raise ValueError('ASR origin has no raw transcript')
    job_id=uuid.uuid4().hex; previous=context.UPLOAD_DIR
    context.UPLOAD_DIR=work
    job={'segments':[],'raw_segments':copy.deepcopy(origin['asr_segments']),
         'diarization_precision':request['diarization_precision'],'min_speakers':None,'max_speakers':None}
    context._set_job_control_defaults(job)
    if request.get('lab_refinement'): job['lab_refinement_request']=request['lab_refinement']
    context.jobs[job_id]=job
    try:
        audio=context._prepare_diarization_audio(job_id,request['audio_path'])
        started=time.monotonic()
        segments=context._run_diarization_worker(job_id,audio,job['raw_segments'],request['hf_token'],
                   request.get('expected_speakers'),request['diarization_model'],request['diarization_mode'],request['diarization_device'])
        return {'segments':segments,'raw_segments':copy.deepcopy(origin['asr_segments']),'turns':job['turns'],
                'original_asr_seconds':origin.get('original_asr_seconds',0.),
                'lab_refinement':job.get('lab_refinement'),'diarization_ran':True,
                'metrics':{**origin.get('pipeline_metrics',{}),'diarization_seconds':time.monotonic()-started,'asr_reused':True}}
    finally:
        context.jobs.pop(job_id,None); context.UPLOAD_DIR=previous


def replay(spec, dataset, reference, context):
    """No ASR/Pyannote model in this process. All context originates in snapshot."""
    import copy
    from backend.lab_suite import read_snapshot
    from backend.lab_metrics import evaluate
    from backend.refinement import FrozenAcousticResolver, RefinementConfig, labeled_turns, refine
    source = read_snapshot(spec['snapshot'], spec['snapshot_key'])
    baseline, turns = source['baseline_segments'], source['turns']
    final, decisions = copy.deepcopy(baseline), []
    variant = spec['variant']; status = 'done'; warnings=[]; model_info={}
    started=time.monotonic()
    semantic={}
    if variant in ('acoustic','acoustic_laya','acoustic_gliner'):
        observation = source.get('acoustic_observations') or {}
        if observation.get('status') != 'done':
            status='degraded'; warnings.append(observation.get('error') or 'Acoustic observations incomplete')
        labeled,_=labeled_turns(turns)
        final,decisions=refine(baseline,labeled,FrozenAcousticResolver(observation.get('decisions',[])),RefinementConfig(**spec['parameters']))
        if any(d['reason']=='refiner_failed' for d in decisions): status='degraded'
    if variant in ('laya_temporal','acoustic_laya','acoustic_gliner'):
        semantic,failure=semantic_pass(baseline,turns,spec['parameters'],decisions if variant!='laya_temporal' else [],
                                      'gliner' if variant=='acoustic_gliner' else 'laya',context,spec.get('root'),spec.get('semantic_cache_only',False),dataset.get('audio_sha256'))
        final=merge_semantic(final,semantic['segments'],semantic['decisions'])
        decisions += semantic['decisions']; model_info=semantic.get('model_info',{})
        if failure or any(d['reason'] in ('refiner_failed','model_unavailable','adapter_pending') for d in semantic['decisions']):
            status='degraded'; warnings.append(failure or 'Semantic model unavailable/failed')
    added=time.monotonic()-started
    baseline_metrics=evaluate(reference,baseline,dataset['duration'],turns['standard'],fixed_mapping=source.get('baseline_speaker_mapping'))
    attribution_mapping=baseline_metrics.get('attribution_speaker_mapping')
    metrics=evaluate(reference,final,dataset['duration'],turns['standard'],fixed_mapping=attribution_mapping)
    # Lexical output and raw turns cannot change in frozen attribution comparisons.
    for k in ('wer','reference_words','word_errors','pyannote_der','pyannote_detail_seconds'):
        if k in baseline_metrics: metrics[k]=baseline_metrics[k]
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    from backend.lab_diagnostics import audit,word_control
    cost=semantic_costs(semantic.get('raw_predictions',[]));saved=cost['saved_equivalent_seconds']
    acoustic_seconds=(source.get('acoustic_observations') or {}).get('seconds',0.)
    origin_seconds=max(0.,source['performance']['total_seconds']-acoustic_seconds)
    acoustic_cost=acoustic_seconds if variant in ('acoustic','acoustic_laya','acoustic_gliner') else 0.
    equivalent_seconds=origin_seconds+acoustic_cost+added+saved
    return {'status':status,'segments':final,'baseline_segments':baseline,'turns':turns,'decisions':decisions,
            'asr_segments':source.get('asr_segments',[]),'raw_predictions':semantic.get('raw_predictions',[]),
            'diagnostics':audit(reference,baseline,final,turns,spec['parameters'],attribution_mapping,decisions,semantic.get('raw_predictions')),
            'word_control':word_control(reference,source.get('asr_segments',[]),turns,dataset['duration'],attribution_mapping),
            'timestamp_diagnostics':source.get('timestamp_diagnostics'),
            'warnings':warnings,'semantic_model_info':model_info,'metrics':metrics,
            'baseline_speaker_mapping':attribution_mapping,'pipeline_metrics':source['pipeline_metrics'],
            'snapshot_key':spec['snapshot_key'],
            'performance':{'total_seconds':equivalent_seconds,'execution_seconds':added,
                           'original_acoustic_seconds':acoustic_cost,'original_origin_seconds':origin_seconds,
                           'original_semantic_seconds':semantic.get('original_inference_seconds',0.),'cached_inference_seconds':saved,
                           'original_semantic_load_seconds':semantic.get('original_load_seconds',0.),
                           'cache_original_seconds':cost['cache_original_seconds'],
                           'equivalent_semantic_load_seconds':cost['equivalent_load_seconds'],
                           'original_semantic_predict_seconds':semantic.get('original_predict_seconds',0.),
                           'refiner_seconds':acoustic_cost+added+saved if variant!='baseline' else 0.,'rtf':equivalent_seconds/dataset['duration'],
                           'preparation_seconds':source['performance']['total_seconds'], 'peak_ram_bytes':max(source['performance']['peak_ram_bytes'],peak if sys.platform=='darwin' else peak*1024),
                           'ram_method':'process_high_water_rss','cache':'frozen_snapshot','gpu_memory_included':False}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    try:
        result = run(json.loads(Path(args.input).read_text()))
        atomic_json(args.output, result)
    except Exception as exc:
        atomic_json(args.output, {'status': 'error', 'error': str(exc),
                    **({'resource_error':{'reason':exc.reason,**exc.details}} if hasattr(exc,'reason') else {})})
        raise SystemExit(1)
