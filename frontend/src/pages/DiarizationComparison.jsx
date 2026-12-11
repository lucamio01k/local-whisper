import { useState } from 'react'
import { reviewRequest } from '../api'
import { AudioWindow } from './LabCharts'

const pct = x => x == null ? '—' : `${(100*x).toFixed(2)}%`
const field = 'bg-gray-900 rounded p-2 text-sm'
function Bars({ title, rows, format = pct }) {
  const max=Math.max(...rows.map(r=>r.value??0),.0001)
  return <section className="space-y-2"><h4 className="text-sm">{title}</h4>{rows.map(r=><button key={r.label} onClick={r.open} className="block w-full text-left text-xs" title={`${r.label}: ${format(r.value)}`}>
    {r.label} · {format(r.value)}
    {r.value!=null&&<span className="block rounded h-2 mt-1 bg-brand-400" style={{width:`${100*r.value/max}%`}}/>}
  </button>)}</section>
}
export default function DiarizationComparison({ campaign }) {
  const [split,setSplit]=useState('evaluation')
  const [channel,setChannel]=useState('all')
  const [asr,setAsr]=useState('qwen')
  const [precision,setPrecision]=useState('all')
  const [gold,setGold]=useState('transcript_025')
  const [detail,setDetail]=useState(null)
  const [error,setError]=useState('')
  const comparison=campaign.diarization_comparison
  const individuals=comparison?.individual?.filter(r=>r.split===split&&r.channel===channel)||[]
  const native=comparison?.native?.filter(r=>r.split===split && r.channel===channel)||[]
  const assignments=comparison?.assignment?.filter(r=>r.split===split && r.channel===channel && r.asr_id===asr && (precision==='all'||r.precision===precision))||[]
  const clips=campaign.datasets.filter(d=>d.split===split && (channel==='all'||d.channel===channel))
  const rows=campaign.assignment_results.filter(r=>r.status==='done' && clips.some(d=>d.id===r.dataset_id) && r.asr_id===asr && (precision==='all'||r.precision===precision))
  async function open(key) {
    try { setDetail(await reviewRequest(`/lab/campaigns/${campaign.id}/cases/${key}`));setError('') }
    catch(e){setError(e.message)}
  }
  const choose = (label,value,change,values) => <label className="text-sm">{label} <select className={field} value={value} onChange={e=>change(e.target.value)}>{values.map(([v,l])=><option key={v} value={v}>{l}</option>)}</select></label>
  const openRow = r => () => {const c=rows.find(v=>v.diarizer===r.diarizer&&(!r.precision||v.precision===r.precision));if(c)void open(c.case_key)}
  return <div className="space-y-4 border border-white/10 rounded p-4" aria-label="Confronto diarizzatori">
    <h3 className="font-medium">Community-1 / Nemotron 3 · turni e parole separati</h3>
    {campaign.fixture && <p className="text-amber-300">Fixture interfaccia, nessun confronto reale fra modelli.</p>}
    {campaign.resource_error&&<p className="text-red-300">Arresto risorse: {campaign.resource_error.reason} · limite {campaign.resource_error.memory_limit_bytes/1024**3} GiB. Qualità non valutabile sui casi interrotti.</p>}
    {Object.entries(campaign.blocked_models||{}).map(([model,v])=><p className="text-red-300 text-sm" key={model}>{model}: {v.reason} · picco RSS {v.peak_ram_bytes==null?'—':(v.peak_ram_bytes/1024**3).toFixed(3)} GiB / footprint {v.peak_footprint_bytes==null?'—':(v.peak_footprint_bytes/1024**3).toFixed(3)} GiB · limite {v.memory_limit_bytes/1024**3} GiB. Altre inferenze modello saltate.</p>)}
    {campaign.turn_results?.some(r=>r.status!=='done')&&<details className="text-xs text-amber-200"><summary>Casi interrotti o saltati ({campaign.turn_results.filter(r=>r.status!=='done').length})</summary>{campaign.turn_results.filter(r=>r.status!=='done').map(r=><p key={r.case_key}>{r.diarizer} · {campaign.datasets.find(d=>d.id===r.dataset_id)?.title||r.dataset_id} · {r.status}: {r.reason||r.error}</p>)}</details>}
    {['running','queued'].includes(campaign.status)&&<p className="text-amber-300 text-sm">Risultati provvisori: confronto soltanto su clip completati dalle configurazioni coinvolte.</p>}
    {Object.entries(campaign.skipped_asr_origins||{}).map(([key,reason])=><p className="text-amber-300 text-xs" key={key}>Replay ASR saltato: {key} · {reason}</p>)}
    <div className="flex flex-wrap gap-3">
      {choose('Partizione',split,setSplit,[['evaluation','Valutazione'],['calibration','Calibrazione']])}
      {choose('Microfono',channel,setChannel,[['all','Entrambi'],['Mix-Headset','Headset'],['Array1-01','Array']])}
      {choose('Gold DER',gold,setGold,[['transcript_025','Turni · collar 250ms'],['transcript_0','Turni · collar zero'],['words_025','Parole · collar 250ms'],['words_0','Parole · collar zero']])}
    </div>
    <p className="text-xs text-gray-400">DER nativo con overlap, senza ASR. Gold parola usa soltanto intervalli reali; pause non riempite. AMI già esaminato e possibili dati di addestramento: confronto esplorativo.</p>
    {individuals.some(r=>r.clips>Math.max(...native.map(n=>n.clips),0))&&<section className="space-y-3 border border-amber-400/30 rounded p-3">
      <h4 className="text-sm text-amber-200">Risultati individuali · fuori confronto abbinato</h4>
      <p className="text-xs text-gray-400">Clip completati riportati senza delta fra modelli. Baseline assente: nessuna conclusione di superiorità. Picchi massimi fra campionamenti supervisore/runtime; output originali conservati.</p>
      {individuals.map(r=><div key={r.diarizer} className="space-y-2 text-sm">
        <button className="text-left w-full" onClick={openRow(r)}>{r.diarizer} · {r.clips}/{clips.length} clip · DER {pct(r.metrics[gold].der)} · conteggio speaker corretto {r.count_correct}/{r.clips}</button>
        <div className="h-2 rounded bg-amber-400" style={{width:`${Math.min(100,100*(r.metrics[gold].der??0))}%`}}/>
        <p className="text-xs">Tempo {r.seconds.toFixed(2)} s · RTF {(r.seconds/(55.5*r.clips)).toFixed(3)} · RSS {r.peak_ram_bytes==null?'—':(r.peak_ram_bytes/1024**3).toFixed(2)} GiB · footprint {r.peak_footprint_bytes==null?'—':(r.peak_footprint_bytes/1024**3).toFixed(2)} GiB</p>
        <div className="overflow-auto"><table className="text-xs w-full"><thead><tr><th>ASR / assegnazione</th><th>WER</th><th>WDER ordinario · errori/parole</th><th>Dirette / ereditate / fallback</th></tr></thead><tbody>{r.assignment.filter(v=>v.asr_id===asr&&(precision==='all'||v.precision===precision)).map(v=><tr key={v.asr_id+v.precision}><td>{v.asr_id} / {v.precision}</td><td>{pct(v.wer)}</td><td>{pct(v.wder)} · {v.speaker_word_errors}/{v.aligned_correct_words}</td><td>{Object.values(v.assignment_counts).join(' / ')}</td></tr>)}</tbody></table></div>
      </div>)}
    </section>}
    {native.map(r=><button key={r.diarizer} className="block w-full text-left text-sm" onClick={()=>{const c=rows.find(v=>v.diarizer===r.diarizer);if(c)void open(c.case_key)}}>
      {r.diarizer} · DER {pct(r.metrics[gold].der)} · {r.clips}/{clips.length} clip abbinati
      {r.metrics[gold].der!=null && <span className="block h-3 rounded mt-1" style={{width:`${Math.max(1,100*r.metrics[gold].der)}%`,background:r.diarizer==='nemotron-3'?'#4ade80':'#94a3b8'}}/>}
    </button>)}
    <div className="overflow-auto"><table className="text-xs w-full text-left"><thead><tr>{['Diarizzatore','DER · errori/secondi speaker','Confusione / persi / falsi allarmi (s)','Conteggio corretto / MAE','Tempo / RTF','RSS / footprint GiB'].map(x=><th className="p-2" key={x}>{x}</th>)}</tr></thead><tbody>{native.map(r=><tr key={r.diarizer}>
      <td className="p-2">{r.diarizer}</td><td className="p-2">{pct(r.metrics[gold].der)} · {r.metrics[gold].error_seconds.toFixed(2)}/{r.metrics[gold].speaker_seconds.toFixed(2)}</td>
      <td className="p-2">{[r.metrics[gold].confusion_seconds,r.metrics[gold].missed_seconds,r.metrics[gold].false_alarm_seconds].map(x=>x.toFixed(2)).join(' / ')}</td>
      <td className="p-2">{r.count_correct}/{r.clips} · {r.count_mae?.toFixed(2)??'—'}</td><td className="p-2">{r.seconds?.toFixed(2)??'—'}s / {r.seconds!=null&&r.clips?(r.seconds/(55.5*r.clips)).toFixed(3):'—'}</td>
      <td className="p-2">{r.peak_ram_bytes==null?'—':(r.peak_ram_bytes/1024**3).toFixed(2)} / {r.peak_footprint_bytes==null?'—':(r.peak_footprint_bytes/1024**3).toFixed(2)}</td>
    </tr>)}</tbody></table></div>
    <div className="flex flex-wrap gap-3">{choose('ASR congelato',asr,setAsr,[['turbo','Turbo'],['qwen','Qwen']])}{choose('Assegnazione',precision,setPrecision,[['all','Entrambe'],['segments','Per segmento'],['words','Per parola']])}</div>
    <div className="grid md:grid-cols-2 gap-4">
      <Bars title="Errori speaker su parole comuni" rows={assignments.map(r=>({label:`${r.diarizer} / ${r.precision}`,value:r.common_wder,open:openRow(r)}))}/>
      <Bars title="Tempo diarizzazione (secondi)" format={v=>v==null?'—':v.toFixed(2)} rows={native.map(r=>({label:r.diarizer,value:r.seconds,open:openRow(r)}))}/>
      <Bars title="Correzioni e nuovi errori rispetto al segmento" format={v=>v==null?'—':String(v)} rows={assignments.flatMap(r=>['correct_corrections','new_errors'].map(k=>({label:`${r.diarizer} / ${r.precision} · ${k==='new_errors'?'nuovi errori':'correzioni'}`,value:r.paired_ids.length?r.outcomes[k]:null,open:openRow(r)})))}/>
      <Bars title="RSS massimo (GiB)" format={v=>v==null?'—':v.toFixed(2)} rows={native.map(r=>({label:r.diarizer,value:r.peak_ram_bytes==null?null:r.peak_ram_bytes/1024**3,open:openRow(r)}))}/>
      <Bars title={`Footprint massimo (GiB) · limite ${campaign.resource_policy?.['nemotron-3']?.rss_gib??'storico'} GiB`} format={v=>v==null?'—':v.toFixed(2)} rows={native.map(r=>({label:r.diarizer,value:r.peak_footprint_bytes==null?null:r.peak_footprint_bytes/1024**3,open:openRow(r)}))}/>
    </div>
    <div className="overflow-auto"><table className="text-xs w-full text-left"><thead><tr>{['Modello / assegnazione','WER invariato','WDER ordinario','WDER comune / parole','WDER comune tempi validi / parole','Dirette / ereditate / fallback','Correzioni / nuovi errori'].map(x=><th className="p-2" key={x}>{x}</th>)}</tr></thead><tbody>{assignments.map(r=><tr key={r.diarizer+r.precision}>
      <td className="p-2">{r.diarizer} / {r.precision}</td><td className="p-2">{pct(r.wer)}</td><td className="p-2">{pct(r.wder)} · {r.speaker_word_errors}/{r.aligned_correct_words}</td>
      <td className="p-2">{pct(r.common_wder)} · {r.common_errors}/{r.common_words}</td><td className="p-2">{pct(r.timed_common_wder)} · {r.timed_common_errors}/{r.timed_common_words}<br/>Copertura gold {r.reference_words?pct(r.timed_common_words/r.reference_words):'—'}</td>
      <td className="p-2">{Object.values(r.assignment_counts).join(' / ')}</td><td className="p-2">{r.outcomes.correct_corrections} / {r.outcomes.new_errors}</td>
    </tr>)}</tbody></table></div>
    <p className="text-xs text-gray-400">Fallback e parole ereditate non diventano timestamp validi. WDER comune confronta stessi token gold, mapping fisso per diarizzatore. Nessun refiner Laya eseguito.</p>
    {comparison?.assessment?.filter(a=>a.asr_id===asr).map(a=><p className="text-sm text-amber-200" key={a.asr_id}>{a.promising?'Promettente, esplorativo':'Evidenza insufficiente / criteri non soddisfatti'} · {a.reasons.join(', ')}. Default invariato.</p>)}
    <p className="text-xs text-amber-200">Partizioni ufficiali AMI: ES2002 train, ES2003 development (entrambi train nella partizione ASR). Nemotron dichiara AMI train/development in addestramento: nessuna conclusione su dati indipendenti.</p>
    <details><summary className="cursor-pointer text-sm">Casi ascoltabili</summary><div className="flex flex-wrap gap-2 mt-2">{rows.map(r=><button key={r.case_key} className="text-xs text-brand-400" onClick={()=>void open(r.case_key)}>{campaign.datasets.find(d=>d.id===r.dataset_id)?.title} · {r.diarizer} · {r.precision}</button>)}</div></details>
    {error&&<p role="alert" className="text-red-300">{error}</p>}
    {detail&&<div className="space-y-2 border-t border-white/10 pt-3">
      <AudioWindow datasetId={detail.dataset_id}/><p className="text-sm">Reference: {detail.reference?.text}</p>
      <p className="text-sm">Testo assegnato: {detail.segments?.map(s=>`${s.speaker||'UNKNOWN'}: ${s.text}`).join(' ')}</p>
      <details><summary>Turni dei due modelli, parole e provenance</summary><pre className="text-xs whitespace-pre-wrap break-words">{JSON.stringify(detail,null,2)}</pre></details>
    </div>}
  </div>
}
