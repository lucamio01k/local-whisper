import { useEffect, useState } from 'react'
import { reviewRequest } from '../api'
import LabCharts, { AudioWindow } from './LabCharts'
import AsrComparison from './AsrComparison'
import DiarizationComparison from './DiarizationComparison'
import FollowupComparison from './FollowupComparison'
import ReplayAudit from './ReplayAudit'
import { activePhase, campaignFromUrl, clockTime, startPolling } from '../lib/labCampaign.mjs'

const field = 'bg-gray-900 border border-white/10 rounded-lg p-2 text-sm'
const statusLabel = status => ({ ready: 'Pronta, non eseguita', queued: 'In coda', running: 'In esecuzione', done: 'Completata', partial: 'Parziale', canceled: 'Annullata', error: 'Errore', interrupted: 'Interrotta' }[status] || status)
const pct = x => x == null ? '—' : `${(100 * x).toFixed(2)}%`

export default function LabCampaign({ initialCampaigns = [] }) {
  const [campaigns, setCampaigns] = useState(initialCampaigns)
  const [id, setId] = useState(() => campaignFromUrl(typeof window === 'undefined' ? '' : window.location.search))
  const [phaseId, setPhaseId] = useState('')
  const [variant, setVariant] = useState('all')
  const [run, setRun] = useState(null)
  const [detail, setDetail] = useState(null)
  const [interval, setAudioInterval] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [readiness,setReadiness] = useState(null)
  const campaign = campaigns.find(c => c.id === id) || campaigns[0]
  useEffect(() => {
    setReadiness(null)
    if (['diarization-comparison-en','speaker-assignment-followup-en','diarization-replay-audit-en'].includes(campaign?.name) && campaign.status==='ready') reviewRequest(`/lab/campaigns/${campaign.id}/readiness`).then(setReadiness).catch(e=>setError(e.message))
  },[campaign?.id,campaign?.status])
  const phase = activePhase(campaign, phaseId)
  async function refresh() { setCampaigns(await reviewRequest('/lab/campaigns')) }
  useEffect(() => {
    return startPolling(() => reviewRequest('/lab/campaigns'), setCampaigns, e => setError(e.message))
  }, [])
  useEffect(() => {
    setRun(null); setDetail(null)
    const url = phaseId.startsWith('sweep:') ? `/lab/campaigns/${campaign.id}/sweeps/${phaseId.slice(6)}` : phase?.run_id && `/lab/runs/${phase.run_id}`
    if (url) return startPolling(() => reviewRequest(url), setRun, e => setError(e.message))
  }, [campaign?.id, phaseId, phase?.run_id])
  async function act(work) {
    setBusy(true); setError('')
    try { await work(); await refresh() } catch (e) { setError(e.message) } finally { setBusy(false) }
  }
  function openCase(row) { setDetail(run?.details?.[row.case_key || row.variant]); setAudioInterval(null) }
  const comparison = run?.comparison || run
  const selected = row => variant === 'all' || row.variant === variant || row.variant === 'baseline'
  const chartRun = run && { ...run, results: comparison.results.filter(selected), aggregates: comparison.aggregates?.filter(selected) }
  const progress = campaign?.progress || {}
  const provisional = ['queued', 'running'].includes(campaign?.status)
  const evaluation = campaign?.phases.find(p => p.number === 3)
  const asrCampaign = campaign?.name === 'asr-comparison-en'
  const replayAudit=campaign?.name==='diarization-replay-audit-en'
  const followup=campaign?.name==='speaker-assignment-followup-en'
  const diarCampaign = campaign?.name === 'diarization-comparison-en'||followup
  const clipTitle = campaign?.datasets.find(d => d.id === progress.clip)?.title || progress.clip
  return <section className="space-y-4 bg-white/5 p-5 rounded-xl" aria-label="Campagna decision model">
    <h2 className="font-semibold">{replayAudit?'Audit replay · Qwen / Turbo / large-v3':followup?'Parole Qwen · CPU · audio continuo':diarCampaign ? 'Confronto diarizzatori · EN' : asrCampaign ? 'Confronto ASR e attribuzione speaker · EN' : 'Campagna decision model · EN'}</h2>
    <p className="text-sm text-gray-400">12 clip AMI · 11,1 minuti · calibrazione e valutazione separate. Preparazione verifica file e reference, senza inferenza.</p>
    {error && <p role="alert" className="text-red-300">{error}</p>}
    <button className="btn-primary" disabled={busy} onClick={() => act(async () => { const r = await reviewRequest('/lab/campaigns', 'POST', { name: 'decision-model-en' }); setId(r.id); setPhaseId('') })}>Prepara campagna senza inferenza</button>
    <button className="btn-primary ml-3" disabled={busy} onClick={() => act(async () => { const r = await reviewRequest('/lab/campaigns', 'POST', { name: 'asr-comparison-en' }); setId(r.id); setPhaseId('') })}>Prepara confronto turbo / v3 / Qwen</button>
    <button className="btn-primary ml-3" disabled={busy} onClick={() => act(async () => { const r = await reviewRequest('/lab/campaigns', 'POST', { name: 'diarization-comparison-en' }); setId(r.id); setPhaseId('') })}>Prepara Community-1 / Nemotron 3</button>
    <button className="btn-primary ml-3" disabled={busy} onClick={() => act(async () => { const r = await reviewRequest('/lab/campaigns', 'POST', { name: 'speaker-assignment-followup-en' }); setId(r.id); setPhaseId('') })}>Prepara followup parole / CPU / continuo</button>
    <button className="btn-primary ml-3" disabled={busy} onClick={() => act(async () => { const r = await reviewRequest('/lab/campaigns', 'POST', { name: 'diarization-replay-audit-en' }); setId(r.id); setPhaseId('') })}>Prepara audit replay · tre ASR</button>
    {campaign && <>
      <label className="block text-sm">Campagna <select className={field} value={campaign.id} onChange={e => { setId(e.target.value); setPhaseId('') }}>{campaigns.map(c => <option key={c.id} value={c.id}>{c.name} · {statusLabel(c.status)} · {c.id.slice(0, 8)}</option>)}</select></label>
      <p className="font-medium">{statusLabel(campaign.status)}</p>
      <div aria-live="polite" className="text-sm space-y-1">
        <p>Fase {progress.phase ?? '—'} / {campaign.phase_count || 4} · {progress.activity || 'In attesa di avvio'} · worker {progress.worker_status || 'idle'}</p>
        <p>Trascorso {clockTime(progress.elapsed_seconds)} · budget residuo {clockTime(progress.budget_remaining_seconds)} (non stima di completamento)</p>
        {progress.wall_elapsed_seconds!=null&&Math.abs(progress.wall_elapsed_seconds-progress.elapsed_seconds)>5&&<p>Durata orologio {clockTime(progress.wall_elapsed_seconds)} · timer processo differente; causa non verificata.</p>}
        <p>{provisional ? 'Casi completati' : 'Ultima attività: casi completati'} {progress.cases_completed ?? 0}/{progress.cases_total ?? '—'} · clip abbinati {progress.paired_clips ?? 0}/{progress.clips_total ?? '—'}</p>
        {clipTitle && <p>{clipTitle} · {progress.variant || 'preparazione'}</p>}
        {progress.worker_rss_bytes != null && <p>Worker RSS {(progress.worker_rss_bytes / 1024 ** 3).toFixed(2)} GiB</p>}
        {progress.worker_footprint_bytes != null && <p>Worker footprint {(progress.worker_footprint_bytes / 1024 ** 3).toFixed(2)} GiB</p>}
        {progress.memory_limit_bytes != null && <p>Tetto worker completo {progress.memory_limit_bytes/1024**3} GiB{provisional&&<> · picchi RSS / footprint {progress.peak_ram_bytes==null?'—':(progress.peak_ram_bytes/1024**3).toFixed(2)} / {progress.peak_footprint_bytes==null?'—':(progress.peak_footprint_bytes/1024**3).toFixed(2)} GiB</>}</p>}
        {provisional && <p>Attività in corso; percentuale non disponibile senza contatori.</p>}
      </div>
      {!replayAudit && !asrCampaign && !diarCampaign && !provisional && evaluation && <p className="text-sm">Valutazione: {evaluation.paired_ids?.length ?? 0}/6 clip abbinati · {campaign.locked?.finalist ? 'Finalista fissato in calibrazione' : 'Default mantenuto: nessun finalista promosso'}</p>}
      {campaign.permutations && <p className="text-xs text-gray-400">Diagnostica etichette: {statusLabel(campaign.permutations.status)} · {campaign.permutations.selected_triggers ?? '—'} trigger selezionati, {campaign.permutations.evaluable_triggers ?? '—'} con più candidati · {campaign.permutations.rows?.filter(row => row.changed_proposal).length ?? '—'} proposte cambiate, {campaign.permutations.rows?.filter(row => row.changed_acceptance).length ?? '—'} accettazioni cambiate. {campaign.permutations.reason}</p>}
      <p className="text-xs text-gray-400">{replayAudit ? 'Solo replay e scoring · 2 thread / 4 GiB · nessun modello caricato · costi inferenza storici' : diarCampaign ? `Community-1 2 thread / Nemotron 3 Q8 4 thread · ${campaign.resource_policy?.['nemotron-3']?.rss_gib??8} GiB per worker completo · ASR Turbo e Qwen congelati · nessun Laya` : asrCampaign ? 'Turbo / large-v3 · whisper.cpp Balanced; Qwen MLX + alignment locale · Community-1 condivisa · 2 thread / 8 GiB' : 'large-v3-turbo · whisper.cpp · Balanced · Community-1 · 2 thread / 8 GiB'} · massimo {replayAudit?'15 minuti':diarCampaign?'30 minuti':'2 ore'}. Canali stesso intervallo correlati; un meeting di valutazione.</p>
      {readiness?.errors.map(e=><p className="text-amber-300 text-sm" key={e}>{e}</p>)}
      {diarCampaign && <p className="text-xs text-amber-200">Runtime Nemotron v0.2.0: 4 thread CPU interni. Costi su risorse diverse da Community-1. Watchdog 250 ms, non quota rigida; server/browser esclusi. Cache storiche non certificano rispetto nuovo limite.</p>}
      {campaign.status === 'ready' && <button className="btn-primary" disabled={busy || ((diarCampaign||replayAudit) && !readiness?.ready)} onClick={() => act(() => reviewRequest(`/lab/campaigns/${campaign.id}/start`, 'POST'))}>{replayAudit?'Avvia replay':'Avvia benchmark reali'} · massimo {replayAudit?'15 minuti':diarCampaign?'30 minuti':'2 ore'}</button>}
      {['queued', 'running'].includes(campaign.status) && <button className="text-amber-300" onClick={() => act(() => reviewRequest(`/lab/campaigns/${campaign.id}/cancel`, 'POST'))}>Annulla campagna</button>}
      {campaign.error && <p className="text-amber-300 text-sm">{campaign.error}</p>}
      <div className="flex gap-4 text-sm text-brand-400"><a href={`/api/lab/campaigns/${campaign.id}/export?format=json`} download>Export JSON</a><a href={`/api/lab/campaigns/${campaign.id}/export?format=csv`} download>Export CSV</a></div>
      {replayAudit && <ReplayAudit key={campaign.id} campaign={campaign} />}
      {asrCampaign && <AsrComparison key={campaign.id} campaign={campaign} />}
      {diarCampaign&&!followup && <DiarizationComparison key={campaign.id} campaign={campaign} />}
      {followup&&<FollowupComparison key={campaign.id} campaign={campaign}/>}
      {followup&&campaign.status==='ready'&&<button className="text-brand-400 text-sm" onClick={()=>act(()=>reviewRequest(`/lab/campaigns/${campaign.id}/prepare-long`,'POST'))}>Recupera AMI continuo · massimo 100 MB · nessuna inferenza</button>}
      <details><summary className="cursor-pointer text-sm">Manifest, criteri e consulenze Gemini</summary>
        <p className="text-sm mt-2">{replayAudit ? 'Indicazioni esplorative: sei clip abbinati, almeno 100 parole comuni, copertura temporale almeno 50%, direzione concorde fra diarizzatori.' : diarCampaign ? 'Promettente se DER migliora almeno 1 punto senza peggiorare WDER comune su almeno 100 parole; gold discordante o copertura debole: giudizio insufficiente.' : 'WDER: guadagno ≥1 punto; precisione ≥90% su ≥20 parole modificate; nuovi errori ≤1/100 parole; DER prodotto: peggioramento ≤1 punto.'} Evidenza insufficiente conserva default. Nessuna promozione automatica.</p>
        <pre className="text-xs whitespace-pre-wrap break-words mt-2">{JSON.stringify({ pipeline: campaign.pipeline, locked: campaign.locked, advisor: campaign.advisor, datasets: campaign.datasets.map(d => ({ id: d.id, title: d.title, split: d.split, source_interval: d.source_interval, channel: d.channel, audio_sha256: d.audio_sha256, reference_sha256: d.reference_sha256 })) }, null, 2)}</pre>
      </details>
      {campaign.phases.some(p=>p.run_id) && <div className="flex flex-wrap gap-3">
        <label className="text-sm">Fase <select className={field} value={phaseId || phase?.run_id || ''} onChange={e => setPhaseId(e.target.value)}>{campaign.phases.map(p => <option key={p.run_id} value={p.run_id}>Fase {p.number} · {p.kind} · {p.status} · {p.run_id.slice(0, 8)}</option>)}{campaign.locked?.sweeps?.map(s => <option key={s.report} value={`sweep:${s.parameters.context_turns}-${s.parameters.semantic_confidence}`}>Sweep · contesto {s.parameters.context_turns} · soglia {s.parameters.semantic_confidence} · {s.paired_ids.length} clip</option>)}</select></label>
        <label className="text-sm">Configurazione <select className={field} value={variant} onChange={e => setVariant(e.target.value)}>{['all', ...campaign.variants].map(v => <option key={v}>{v}</option>)}</select></label>
      </div>}
      {phase?.assessment?.map(a => <p key={a.variant} className="text-sm">{a.variant}: {a.promising ? 'Promettente, esplorativo' : 'Evidenza insufficiente / criteri non soddisfatti'} · {a.paired_ids.length} clip abbinate · precisione {pct(a.precision)} · {a.reasons.join(', ')}</p>)}
      {run?.error && <p className="text-amber-300 text-sm">{run.error}</p>}
      {run && <p className="text-sm text-gray-400">{provisional ? 'Risultati provvisori' : 'Risultati salvati'} · confronto su {run.comparison?.paired_ids.length ?? '—'} clip abbinati, {run.comparison?.paired_slots ?? '—'} intervalli/ripetizioni. Solo casi completati da tutte le configurazioni del run.</p>}
      <LabCharts run={chartRun} onCase={openCase} />
      {detail && <div className="space-y-3 border border-white/10 p-4 rounded-lg">
        <h3 className="font-medium">Detector → candidati → proposta → accettazione</h3>
        <AudioWindow datasetId={detail.dataset_id || run.dataset.id} interval={interval} />
        <p className="text-sm">Reference: {detail.reference?.text || '—'}</p>
        <p className="text-sm">Baseline: {detail.baseline_segments.map(s => `${s.speaker || 'UNKNOWN'}: ${s.text}`).join(' ')}</p>
        <p className="text-sm">Risultato: {detail.segments.map(s => `${s.speaker || 'UNKNOWN'}: ${s.text}`).join(' ')}</p>
        <p className="text-sm">Controllo per parola: {detail.word_control?.status || 'non disponibile'} · WDER {pct(detail.word_control?.metrics?.wder)}</p>
        <pre className="text-xs whitespace-pre-wrap">{JSON.stringify(detail.diagnostics?.counts || null, null, 2)}</pre>
        {detail.diagnostics?.cases?.map(c => <details key={c.segment_id} className="text-sm border-t border-white/10 pt-2"><summary>{c.start.toFixed(1)}–{c.end.toFixed(1)} s · detector {c.detected ? 'sì' : 'no'} · proposta {c.raw_outcome || 'non valutabile'} · {c.policy || 'nessuna decisione'}</summary><button className="text-brand-400" onClick={() => setAudioInterval([c.start, c.end])}>Ascolta intervallo</button><p>{c.text}</p><pre className="text-xs whitespace-pre-wrap">{JSON.stringify(c, null, 2)}</pre></details>)}
        <pre className="text-xs whitespace-pre-wrap">{JSON.stringify(detail.performance, null, 2)}</pre>
      </div>}
    </>}
  </section>
}
