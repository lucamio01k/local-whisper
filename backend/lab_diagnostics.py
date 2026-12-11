"""Gold-based audit only. Nothing in this module is an inference input."""
from collections import Counter
from backend.lab_metrics import normalized, correct_pairs
from backend.refinement import RefinementConfig, detect, labeled_turns
from backend.quality import valid_interval, assign_speakers


def tokens(segments):
    rows=[]
    for s in segments:
        words=s.get('words') or []
        if [t for w in words for t in normalized(w.get('word',''))]==normalized(s.get('text','')):
            for w in words:
                rows.extend({'token':t,'speaker':w.get('speaker',s.get('speaker')),'segment_id':s['id'],'timing':w} for t in normalized(w.get('word','')))
        else:
            rows.extend({'token':t,'speaker':s.get('speaker'),'segment_id':s['id'],'timing':None} for t in normalized(s.get('text','')))
    return rows


def audit(reference, baseline, final, turns, parameters, mapping, decisions, raw=None):
    labeled,_=labeled_turns(turns)
    evidence={e.segment['id']:e for e in detect(baseline,labeled,RefinementConfig(**parameters))}
    by_decision={d['segment_id']:d for d in decisions}
    proposals={i['segment_id']:i['resolution'] for i in (raw or [])}
    before,after=tokens(baseline),tokens(final)
    gold=[{'token':t,'speaker':w.get('speaker'),'timing':w} for w in reference.get('words',[]) for t in normalized(w.get('word',''))]
    usable=bool(reference.get('verified') and mapping is not None and gold and
                all(w['speaker'] for w in gold) and
                [w['token'] for w in gold]==normalized(reference.get('text','')) and
                [w['token'] for w in before]==[w['token'] for w in after])
    counts=Counter(); word_rows=[]
    if usable:
        # Partial UEM follows lexical scorer's midpoint contract for both sides.
        regions=reference.get('uem',[[0,float('inf')]])
        def within(w):
            return not valid_interval(w or {}) or any(a<=(w['start']+w['end'])/2<b for a,b in regions)
        gold=[w for w in gold if within(w['timing'])]
        allowed=[i for i,w in enumerate(before) if within(w['timing'])]
        pairs=correct_pairs([w['token'] for w in gold],[before[i]['token'] for i in allowed])
        for gi,local in pairs:
            hi=allowed[local]; g=gold[gi]; b,f=before[hi],after[hi]
            old,new=mapping.get(b['speaker']),mapping.get(f['speaker'])
            changed=b['speaker']!=f['speaker']; wrong=old!=g['speaker']; counts['matched_words']+=1
            if wrong: counts['baseline_word_errors']+=1
            if changed:
                counts['changed_matched_words']+=1
                if not wrong and new!=g['speaker']: counts['new_word_errors']+=1
            timed=valid_interval(g['timing']) and valid_interval(b['timing'] or {}) and not b['timing'].get('timing_issue')
            reliable=False
            if timed:
                gm=(g['timing']['start']+g['timing']['end'])/2; hm=(b['timing']['start']+b['timing']['end'])/2
                targets={s for a,z,s in reference.get('turns',[]) if a<=gm<z}
                reliable=(targets=={g['speaker']} and g['timing']['start']-.25<=hm<=g['timing']['end']+.25)
            if reliable:
                counts['temporal_valid_words']+=1
                if changed:
                    counts['scored_changed_words']+=1
                    counts['correct_changed_words' if new==g['speaker'] else 'incorrect_changed_words']+=1
                if wrong:
                    counts['detected_error_words' if b['segment_id'] in evidence else 'missed_error_words']+=1
            word_rows.append({'segment_id':b['segment_id'],'word':g['token'],'expected':g['speaker'],
                              'before_error':wrong,'after_error':new!=g['speaker'],'changed':changed,'temporally_valid':reliable})
    cases=[]
    for s in baseline:
        sid=s['id']; e=evidence.get(sid); decision=by_decision.get(sid); proposal=proposals.get(sid)
        words=[w for w in word_rows if w['segment_id']==sid and w['temporally_valid']]
        speakers={w['expected'] for w in words}
        mixed=len({sp for a,b,sp in reference.get('turns',[]) if a<s['end'] and b>s['start']})>1
        expected=next(iter(speakers)) if len(speakers)==1 and not mixed else None
        candidates=e.candidates if e else []
        covered=any(mapping.get(c)==expected for c in candidates) if expected and mapping else None
        if expected and e:
            counts['candidate_cases']+=1; counts['covered_candidate_cases']+=bool(covered)
            if not covered: counts['unrepresentable_candidate_cases']+=1
        outcome=(None if not proposal else 'unavailable' if proposal.get('reason') in ('model_unavailable','adapter_pending','refiner_failed') else
                 'unknown' if proposal['speaker']=='UNKNOWN' else None if not expected else
                 'correct' if mapping.get(proposal['speaker'])==expected else 'wrong')
        if outcome: counts['raw_'+outcome]+=1
        # Segment-level bound respects actual candidate vocabulary and relabel granularity.
        if e and words and not mixed and mapping:
            errors=sum(w['before_error'] for w in words)
            best=min((sum(mapping.get(c)!=w['expected'] for w in words) for c in candidates),default=errors)
            counts['oracle_reducible_word_errors']+=max(0,errors-best)
        blocks=[]
        if decision and not decision.get('accepted'):
            if decision.get('proposal') in candidates:
                if decision.get('confidence',0)<decision.get('threshold',0): blocks.append('threshold')
                others=[v for k,v in decision.get('scores',{}).items() if k!=decision.get('proposal')]
                if decision.get('confidence',0)-max(others,default=0)<decision.get('margin_threshold',0): blocks.append('margin')
            if decision.get('policy') in ('acoustic_semantic_conflict','no_independent_speaker_support'): blocks.append('veto')
        confirmation=bool(decision and decision.get('accepted') and not decision.get('changed'))
        abstention=bool(decision and not decision.get('accepted'))
        counts['confirmations']+=confirmation; counts['abstentions']+=abstention
        counts.update('blocked_'+b for b in blocks)
        counts['mixed_or_overlap_cases']+=mixed
        counts['insufficient_reference_cases']+=not bool(words)
        cases.append({'segment_id':sid,'start':s['start'],'end':s['end'],'text':s.get('text'),
                      'detected':bool(e),'candidates':candidates,'candidate_covered':covered,'gold_speaker':expected,
                      'mixed_or_overlap':mixed,'raw_outcome':outcome,'proposal':proposal,
                      'policy':decision.get('policy') if decision else None,
                      'confirmation':confirmation,'abstention':abstention,'blocks':blocks,
                      'changed':bool(decision and decision.get('changed')),
                      'missed_error_words':sum(w['before_error'] for w in words) if not e else 0})
    for name in ('matched_words','new_word_errors','changed_matched_words','temporal_valid_words','scored_changed_words',
                 'correct_changed_words','incorrect_changed_words','baseline_word_errors','missed_error_words','detected_error_words',
                 'candidate_cases','covered_candidate_cases','unrepresentable_candidate_cases','oracle_reducible_word_errors',
                 'raw_correct','raw_wrong','raw_unknown','raw_unavailable','confirmations','abstentions','blocked_threshold','blocked_margin','blocked_veto',
                 'mixed_or_overlap_cases','insufficient_reference_cases'):
        counts.setdefault(name,0)
    if raw is None:
        for name in ('raw_correct','raw_wrong','raw_unknown','raw_unavailable'): counts[name]=None
    return {'available':usable,'counts':dict(counts) if usable else {k:None for k in counts},'cases':cases,
            'policies':dict(Counter(d.get('policy','unknown') for d in decisions)),
            'note':'Gold only in scoring. Temporal diagnostics: gold unique speaker and predicted midpoint within gold word ±250ms. Oracle is a bound, never a pipeline.'}


def word_control(reference, source, turns, duration, mapping=None):
    from backend.lab_metrics import evaluate
    from backend.lab_asr_worker import timestamp_diagnostics
    timing=timestamp_diagnostics(source,duration)
    if not timing['control_eligible']:
        return {'status':'unavailable','reason':'Genuine consistent word timestamps required','metrics':None,'timestamp_diagnostics':timing}
    words=[w for s in source for w in s.get('words',[])]
    if not words or any(not valid_interval(w) or w.get('timing_issue') for w in words):
        return {'status':'unavailable','reason':'Genuine consistent word timestamps required','metrics':None}
    if any(normalized(s.get('text',''))!=[t for w in s.get('words',[]) for t in normalized(w.get('word',''))] for s in source):
        return {'status':'unavailable','reason':'Word/text mismatch','metrics':None}
    segments=assign_speakers(source,turns['standard'],turns.get('exclusive'),'words')
    return {'status':'done','segments':segments,'metrics':evaluate(reference,segments,duration,turns['standard'],fixed_mapping=mapping)}
