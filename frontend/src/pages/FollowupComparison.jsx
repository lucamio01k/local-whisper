import { useState } from 'react'
import { reviewRequest } from '../api'
import DiarizationComparison from './DiarizationComparison'
import { AudioWindow } from './LabCharts'

const pct=v=>v==null?'—':`${(100*v).toFixed(2)}%`
const field='bg-gray-900 rounded p-2 text-sm'
export default function FollowupComparison({campaign}) {
  const [phase,setPhase]=useState('1'),[split,setSplit]=useState('evaluation'),[channel,setChannel]=useState('all'),[asr,setAsr]=useState('qwen'),[detail,setDetail]=useState(null),[error,setError]=useState('')
  const rows=(campaign.followup_comparison||[]).filter(r=>r.split===split&&r.channel===channel&&r.asr_id===asr)
  const clips=campaign.datasets.filter(d=>d.split===split&&(channel==='all'||d.channel===channel))
  const long=campaign.long_result,series=long?.performance?.memory_series||[]
  const seconds=Math.max(1,...series.map(p=>p.seconds)),maximum=Math.max(4*1024**3,...series.flatMap(p=>[p.rss_bytes||0,p.footprint_bytes||0]))
  const points=key=>series.filter(p=>p[key]!=null).map(p=>`${10+380*p.seconds/seconds},${150-140*p[key]/maximum}`).join(' ')
  async function open(precision) {
    const row=campaign.replay_results.find(r=>r.asr_id===asr&&r.precision===precision&&clips.some(d=>d.id===r.dataset_id))
    if(!row)return
    try{setDetail(await reviewRequest(`/lab/campaigns/${campaign.id}/cases/${row.case_key}`));setError('')}catch(e){setError(e.message)}
  }
  return <section className="space-y-4 border border-white/10 p-4 rounded" aria-label="Followup parole e diarizzazione">
    <label>Risultati fase <select className={field} value={phase} onChange={e=>setPhase(e.target.value)}><option value="1">1 · Parole salvate / adattatore</option><option value="2">2 · CPU / Metal</option><option value="3">3 · Audio continuo</option></select></label>
    {phase==='1'&&<>
      <h3>Stessi ASR e turni: segmento / parola precedente / parola corretta</h3>
      <div className="flex gap-2 flex-wrap"><label>Partizione <select className={field} value={split} onChange={e=>setSplit(e.target.value)}><option value="evaluation">Valutazione</option><option value="calibration">Calibrazione</option></select></label><label>Microfono <select className={field} value={channel} onChange={e=>setChannel(e.target.value)}><option value="all">Entrambi</option><option value="Mix-Headset">Headset</option><option value="Array1-01">Array</option></select></label><label>ASR <select className={field} value={asr} onChange={e=>setAsr(e.target.value)}><option value="qwen">Qwen</option><option value="turbo">Turbo</option></select></label></div>
      <p className="text-xs text-gray-400">Confronto abbinato, stessi token gold. ASR e turni già calcolati; tempi mostrati sono solo replay. Costi originali conservati in export. Nessuna promozione automatica.</p>
      {rows.map(r=><button key={r.precision} className="block w-full text-left text-sm" onClick={()=>void open(r.precision)}>{r.precision} · WDER comune {pct(r.common_wder)} · {r.common_errors}/{r.common_words} parole · {r.paired_clips}/{clips.length} clip{r.common_wder!=null&&<span className="block h-3 rounded bg-brand-400" style={{width:`${Math.min(100,100*r.common_wder)}%`}}/>}</button>)}
      <div className="overflow-auto"><table className="text-xs w-full"><thead><tr>{['Assegnazione','WER','WDER proprio','Comune con tempi validi / copertura gold','Dirette / ereditate / fallback','Correzioni / nuovi errori','Replay s'].map(s=><th key={s}>{s}</th>)}</tr></thead><tbody>{rows.map(r=><tr key={r.precision}><td>{r.precision}</td><td>{pct(r.wer)}</td><td>{pct(r.wder)} · {r.speaker_word_errors}/{r.aligned_correct_words}</td><td>{pct(r.timed_common_wder)} · {r.timed_common_errors}/{r.timed_common_words} · {r.reference_words?pct(r.timed_common_words/r.reference_words):'—'}</td><td>{Object.values(r.assignment_counts).join(' / ')}</td><td>{r.outcomes.correct_corrections} / {r.outcomes.new_errors}</td><td>{r.total_seconds?.toFixed(3)??'—'}</td></tr>)}</tbody></table></div>
      {error&&<p role="alert">{error}</p>}
      {detail&&<div className="space-y-2"><AudioWindow datasetId={detail.dataset_id}/><p className="text-sm">Reference: {detail.reference?.text}</p><p className="text-sm">Testo originale: {detail.source?.map(s=>s.text).join(' ')}</p><p className="text-sm">Risultato: {detail.segments?.map(s=>`${s.speaker||'UNKNOWN'}: ${s.text}`).join(' ')}</p><details><summary>Parole, intervalli e motivi fallback</summary><pre className="text-xs whitespace-pre-wrap break-words">{JSON.stringify(detail,null,2)}</pre></details></div>}
    </>}
    {phase==='2'&&<DiarizationComparison campaign={campaign}/>}
    {phase==='3'&&<div className="space-y-3"><h3>Nemotron: 10 minuti continui</h3><p>{long?.status||'Non eseguita'} · {long?.reason||campaign.long_preparation?.reason||''}</p><p className="text-xs text-gray-400">Mapping unico sul file; finestre successive non ricalibrano identità. Prova su AMI già esaminato, non test indipendente.</p>
      {long?.performance&&<p className="text-sm">Tempo {long.performance.total_seconds?.toFixed(2)} s · RSS {long.performance.peak_ram_bytes==null?'—':(long.performance.peak_ram_bytes/1024**3).toFixed(3)} GiB · footprint {long.performance.peak_footprint_bytes==null?'—':(long.performance.peak_footprint_bytes/1024**3).toFixed(3)} GiB · limite 4 GiB</p>}
      {!!series.length&&<><svg viewBox="0 0 400 165" className="w-full" role="img" aria-label="RSS e footprint durante inferenza continua"><line x1="10" x2="390" y1={150-140*4*1024**3/maximum} y2={150-140*4*1024**3/maximum} stroke="#fbbf24" strokeDasharray="4 4"/><polyline fill="none" stroke="#38bdf8" points={points('rss_bytes')}/><polyline fill="none" stroke="#4ade80" points={points('footprint_bytes')}/></svg><p className="text-xs">Azzurro RSS, verde footprint, tratteggio 4 GiB · tempo reale 0–{seconds.toFixed(1)} s. Intervallo obiettivo 250 ms; traccia esterna parziale ({series.length} campioni), picchi includono monitor nativo.</p></>}
      <div className="overflow-auto"><table className="text-xs w-full"><thead><tr>{['Audio s','Speaker','DER turni 250 ms / zero','DER parola 250 ms / zero'].map(s=><th key={s}>{s}</th>)}</tr></thead><tbody>{long?.windows?.map(w=><tr key={w.start}><td>{w.start}–{w.end}</td><td>{w.speaker_count}</td><td>{pct(w.metrics.transcript_025?.der)} / {pct(w.metrics.transcript_0?.der)}</td><td>{pct(w.metrics.words_025?.der)} / {pct(w.metrics.words_0?.der)}</td></tr>)}</tbody></table></div>
      {long?.dataset_id&&<AudioWindow datasetId={long.dataset_id}/>}
    </div>}
  </section>
}
