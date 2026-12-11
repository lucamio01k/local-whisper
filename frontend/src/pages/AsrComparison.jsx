import { useState } from 'react'
import { reviewRequest } from '../api'
import { AudioWindow } from './LabCharts'

const percent = x => x == null ? '—' : `${(100 * x).toFixed(2)}%`
const colors = { turbo: '#94a3b8', v3: '#38bdf8', qwen: '#4ade80' }

export default function AsrComparison({ campaign }) {
  const [split, setSplit] = useState('evaluation')
  const [channel, setChannel] = useState('all')
  const [metric, setMetric] = useState('wer')
  const [detail, setDetail] = useState(null)
  const [error, setError] = useState('')
  const [interval, setIntervalAudio] = useState(null)
  const view = campaign.asr_comparison?.[split]
  const groups = view?.aggregates.filter(r => r.channel === channel) || []
  const selectedClips = campaign.datasets.filter(d => d.split === split && (channel === 'all' || d.channel === channel)).length
  const costMetric = ['total_seconds', 'rtf', 'peak_ram_bytes'].includes(metric)
  const metricValue = row => !row.clips ? null : metric === 'common_wder' ? row.common?.scores[row.asr_id]?.wder : metric === 'peak_ram_bytes' ? row.peak_ram_bytes / 1024 ** 3 : row[metric]
  const format = value => value == null ? '—' : costMetric ? `${value.toFixed(3)} ${metric === 'total_seconds' ? 's' : metric === 'peak_ram_bytes' ? 'GiB' : 'RTF'}` : percent(value)
  const max = Math.max(.01, ...groups.map(r => metricValue(r) || 0))
  const rows = view?.rows.filter(r => channel === 'all' || campaign.datasets.find(d => d.id === r.dataset_id)?.channel === channel) || []
  async function open(row) {
    setError(''); setIntervalAudio(null)
    try {
      const run = await reviewRequest(`/lab/runs/${row.run_id}`)
      setDetail({ ...run.details[row.case_key], asr_id: row.asr_id, dataset_id: row.dataset_id })
    } catch (e) { setError(e.message) }
  }
  return <div className="space-y-4 border border-white/10 rounded-lg p-4" aria-label="Confronto ASR">
    <h3 className="font-medium">Turbo / v3 / Qwen · confronto abbinato</h3>
    {campaign.fixture && <p className="text-amber-300">Fixture interfaccia: copie di risultati precedenti, senza nuove inferenze. Valori non sono confronto reale fra ASR.</p>}
    <div className="flex flex-wrap gap-3 text-sm">
      <label>Partizione <select className="bg-gray-900 p-2 rounded" value={split} onChange={e => setSplit(e.target.value)}>{['calibration', 'evaluation'].map(s => <option key={s}>{s}</option>)}</select></label>
      <label>Microfono <select className="bg-gray-900 p-2 rounded" value={channel} onChange={e => setChannel(e.target.value)}>{['all', 'Mix-Headset', 'Array1-01'].map(s => <option key={s}>{s}</option>)}</select></label>
      <label>Grafico <select className="bg-gray-900 p-2 rounded" value={metric} onChange={e => setMetric(e.target.value)}>{['wer', 'wder', 'common_wder', 'der', 'pyannote_der', 'timestamp_coverage', 'total_seconds', 'rtf', 'peak_ram_bytes'].map(s => <option key={s}>{s}</option>)}</select></label>
    </div>
    <p className="text-sm text-gray-400">{groups[0]?.clips || 0}/{selectedClips} clip completati da tutte configurazioni disponibili. Subset comune condizionato a parole trascritte correttamente; copertura sempre esposta.</p>
    {campaign.asr_configurations?.filter(c => campaign.asr_availability?.[c.id]?.available === false).map(c => <p key={c.id} className="text-amber-300 text-sm">{c.id}: saltato · {campaign.asr_availability[c.id].reason}</p>)}
    {groups.map(row => {
      const value = metricValue(row)
      const base = groups.find(r => r.asr_id === 'turbo')
      const baseValue = base && metricValue(base)
      return <button key={row.asr_id} className="block w-full text-left text-sm" onClick={() => { const r = rows.find(r => r.asr_id === row.asr_id); if (r) void open(r) }}>
        {row.asr_id} · {metric}: {format(value)} · Δ turbo {format(value != null && baseValue != null ? value - baseValue : null)}
        {value != null && <span className="block rounded h-3 mt-1" style={{ width: `${Math.max(1, value / max * 100)}%`, background: colors[row.asr_id] }} />}
      </button>
    })}
    <div className="overflow-x-auto"><table className="text-xs w-full text-left"><thead><tr>{['ASR', 'WER', 'WDER', 'WDER comune', 'Parole comuni/gold', 'DER prodotto', 'DER Community-1', 'Timestamp validi', 'Controllo parola', 'Secondi / RTF', 'RSS GiB'].map(h => <th className="p-2" key={h}>{h}</th>)}</tr></thead><tbody>
      {groups.map(r => <tr className="border-t border-white/10" key={r.asr_id}>
        <td className="p-2">{r.asr_id}</td><td className="p-2">{percent(r.wer)} · {r.word_errors}/{r.reference_words}</td>
        <td className="p-2">{percent(r.wder)} · {r.speaker_word_errors}/{r.aligned_correct_words}</td>
        <td className="p-2">{percent(r.common?.scores[r.asr_id]?.wder)}</td><td className="p-2">{r.common?.words ?? '—'}/{r.common?.reference_words ?? '—'} · {percent(r.common?.coverage)}</td>
        <td className="p-2">{percent(r.der)}</td><td className="p-2">{percent(r.pyannote_der)}</td>
        <td className="p-2">{percent(r.timestamp_coverage)} · {r.valid_timestamp_words}/{r.timestamp_tokens}</td>
        <td className="p-2">{r.word_control_clips}/{r.clips} clip · {percent(r.word_control?.wder)}{r.word_control_baseline && <span> · baseline stessi clip {percent(r.word_control_baseline.wder)}</span>}<br />Subset comune: {percent(r.common?.word_control_scores[r.asr_id]?.wder)} · baseline {percent(r.common?.word_control_baseline_scores[r.asr_id]?.wder)} · {r.common?.word_control_words ?? 0} parole</td>
        <td className="p-2">{r.clips ? r.total_seconds.toFixed(2) : '—'} / {r.rtf?.toFixed(3) ?? '—'}</td><td className="p-2">{r.clips ? (r.peak_ram_bytes / 1024 ** 3).toFixed(2) : '—'}</td>
      </tr>)}
    </tbody></table></div>
    <p className="text-xs text-gray-400">Tempo equivalente include diarizzazione condivisa; costo fisico condiviso contato una volta nel budget. RSS include picco turni, ASR e replay; memoria GPU non interamente coperta. Valutazione già esaminata, canali correlati: risultati esplorativi.</p>
    {campaign.locked && <p className="text-sm">Candidato congelato su calibrazione: {campaign.locked.asr_id || 'nessuno'} · {campaign.locked.reason}. Default produzione invariato.</p>}
    {campaign.asr_audit && <p className="text-sm text-amber-200">Decision model: {campaign.asr_audit.status === 'unavailable' ? 'non eseguito: controllo per parola non valutabile su tutti i sei clip del candidato. Nessuna conclusione sul beneficio Laya.' : campaign.asr_audit.reason || 'Quattro varianti su origine congelata; nessuna promozione automatica.'}</p>}
    <details><summary className="cursor-pointer text-sm">Clip abbinati ascoltabili</summary><div className="flex flex-wrap gap-2 mt-2">{rows.map(r => <button key={`${r.asr_id}:${r.case_key}`} className="text-xs text-brand-400" onClick={() => void open(r)}>{r.asr_id} · {campaign.datasets.find(d => d.id === r.dataset_id)?.title || r.dataset_id}</button>)}</div></details>
    {error && <p role="alert" className="text-red-300">{error}</p>}
    {detail && <div className="space-y-2 border-t border-white/10 pt-3">
      <p className="text-sm">{detail.asr_id} · dettaglio audio/reference/parole</p>
      <AudioWindow datasetId={detail.dataset_id} interval={interval} />
      <p className="text-sm">Reference: {detail.reference?.text || '—'}</p>
      <p className="text-sm">Baseline: {detail.baseline_segments.map(s => `${s.speaker || 'UNKNOWN'}: ${s.text}`).join(' ')}</p>
      <p className="text-sm">Controllo parola: {detail.word_control?.reason || detail.word_control?.status} · {percent(detail.word_control?.metrics?.wder)}</p>
      {detail.word_control?.segments && <p className="text-sm">{detail.word_control.segments.map(s => `${s.speaker || 'UNKNOWN'}: ${s.text}`).join(' ')}</p>}
      {detail.timestamp_diagnostics?.cases?.map((c, i) => <details key={i}><summary className="cursor-pointer text-xs">Timestamp {c.start}–{c.end}s · {c.issues.join(', ') || 'parole incoerenti'}</summary><button className="text-xs text-brand-400" onClick={() => setIntervalAudio([Math.max(0, c.start || 0), c.end || 55.5])}>Ascolta</button><pre className="text-xs whitespace-pre-wrap">{JSON.stringify(c, null, 2)}</pre></details>)}
      <details><summary className="cursor-pointer text-sm">Parole native, turni e costi</summary><pre className="text-xs whitespace-pre-wrap">{JSON.stringify({ asr_segments: detail.asr_segments, turns: detail.turns?.standard, pipeline_metrics: detail.pipeline_metrics, performance: detail.performance }, null, 2)}</pre></details>
    </div>}
  </div>
}
