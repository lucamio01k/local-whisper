import { useState, useEffect } from 'react'
import { Save, Eye, EyeOff, ExternalLink, CheckCircle } from 'lucide-react'
import { fetchConfig, saveConfig } from '../api'
import SpeakerAssignmentHint from '../components/SpeakerAssignmentHint'

const WHISPER_MODELS = [
  { id: 'tiny', label: 'Tiny' },
  { id: 'base', label: 'Base' },
  { id: 'small', label: 'Small' },
  { id: 'medium', label: 'Medium' },
  { id: 'large-v2', label: 'Large v2' },
  { id: 'large-v3', label: 'Large v3' },
  { id: 'large-v3-turbo', label: 'Large v3 Turbo' },
  { id: 'qwen3-asr-1.7b', label: 'Qwen3-ASR 1.7B (MLX)' },
]

const PERFORMANCE_PROFILES = [
  { id: 'fast', label: 'Veloce', desc: 'beam 1, senza timestamp parola' },
  { id: 'balanced', label: 'Bilanciato', desc: 'beam 3, senza timestamp parola' },
  { id: 'quality', label: 'Qualità', desc: 'beam 5, timestamp parola attivi' },
]

const DIARIZATION_START_MODES = [
  { id: 'auto', label: 'Automatica', desc: 'Dopo la trascrizione' },
  { id: 'after', label: 'Dopo, manuale', desc: 'Mostra prima il testo' },
  { id: 'off', label: 'Spenta', desc: 'Nessuna diarizzazione' },
]

const DIARIZATION_DEVICES = [
  { id: 'auto', label: 'Auto', desc: 'Sceglie il device disponibile' },
  { id: 'cpu', label: 'CPU', desc: 'Più controllabile, spesso più fresca' },
  { id: 'mps', label: 'MPS', desc: 'Apple GPU, più veloce ma sperimentale' },
]

export default function SettingsPage() {
  const [cfg, setCfg] = useState({
    hf_token: '',
    default_model: 'small',
    whisper_backend_preference: 'auto',
    performance_profile: 'balanced',
    diarization_enabled: true,
    diarization_start: 'auto',
    diarization_device: 'auto',
    diarization_model: 'community-1',
    diarization_mode: 'conservative',
  })
  const [showToken, setShowToken] = useState(false)
  const [saved, setSaved] = useState(false)
  const [loading, setLoading] = useState(true)
  const [diarizers, setDiarizers] = useState([])

  useEffect(() => {
    fetch('/api/diarization/models').then(r => r.json()).then(setDiarizers).catch(() => {})
    fetchConfig()
      .then(data => { setCfg(data); setLoading(false) })
      .catch(() => setLoading(false))
  }, [])

  async function handleSave() {
    try {
      await saveConfig(cfg)
      setSaved(true)
      setTimeout(() => setSaved(false), 2500)
    } catch (e) {
      alert(e.message)
    }
  }

  if (loading) return <div className="text-gray-500 text-sm p-8">Caricamento…</div>

  return (
    <div className="max-w-xl space-y-8">
      <div>
        <h1 className="text-xl font-semibold text-white">Impostazioni</h1>
        <p className="text-sm text-gray-500 mt-1">Configurazione locale — nessun dato inviato a server esterni.</p>
      </div>

      <div className="card p-6 space-y-3">
        <label className="block text-sm">Glossario predefinito<textarea className="input w-full" maxLength={4000} value={cfg.glossary || ''} onChange={e => setCfg({ ...cfg, glossary: e.target.value })} /></label>
        <label className="block text-sm">Precisione diarizzazione<select className="input w-full" value={cfg.diarization_precision || 'segments'} onChange={e => setCfg({ ...cfg, diarization_precision: e.target.value })}><option value="segments">Per segmento</option><option value="words">Per parola (sperimentale)</option></select></label>
        <p className="text-xs text-gray-400">Glossario suggerito al riconoscimento, senza sostituzioni automatiche.</p>
      </div>
      {/* HuggingFace token */}
      <div className="card p-6 space-y-4">
        <div>
          <h2 className="font-semibold text-gray-200">Token HuggingFace</h2>
          <p className="text-sm text-gray-500 mt-1">
            Necessario per il download dei modelli di diarizzazione (pyannote).
            Ottieni un token su{' '}
            <a
              href="https://huggingface.co/settings/tokens"
              target="_blank"
              rel="noreferrer"
              className="text-brand-400 hover:text-brand-300 inline-flex items-center gap-0.5"
            >
              huggingface.co <ExternalLink size={11} />
            </a>
            {' '}e accetta i termini dei modelli{' '}
            <a
              href="https://huggingface.co/pyannote/speaker-diarization-community-1"
              target="_blank"
              rel="noreferrer"
              className="text-brand-400 hover:text-brand-300 inline-flex items-center gap-0.5"
            >
              pyannote/speaker-diarization-community-1 <ExternalLink size={11} />
            </a>
            {' '}e{' '}
            <a
              href="https://huggingface.co/pyannote/speaker-diarization-3.1"
              target="_blank"
              rel="noreferrer"
              className="text-brand-400 hover:text-brand-300 inline-flex items-center gap-0.5"
            >
              pyannote/speaker-diarization-3.1 <ExternalLink size={11} />
            </a>.
          </p>
        </div>

        <div>
          <label className="label">Token (hf_...)</label>
          <div className="relative">
            <input
              type={showToken ? 'text' : 'password'}
              className="input pr-10"
              placeholder="hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
              value={cfg.hf_token}
              onChange={(e) => setCfg(c => ({ ...c, hf_token: e.target.value }))}
            />
            <button
              onClick={() => setShowToken(v => !v)}
              className="absolute right-3 top-1/2 -translate-y-1/2 text-gray-500 hover:text-gray-300"
            >
              {showToken ? <EyeOff size={16} /> : <Eye size={16} />}
            </button>
          </div>
        </div>

        {cfg.hf_token_set && !cfg.hf_token && (
          <p className="text-xs text-green-400 flex items-center gap-1">
            <CheckCircle size={12} /> Token già salvato — lascia vuoto per mantenerlo.
          </p>
        )}
      </div>

      {/* Transcription */}
<div className="card p-6 space-y-4">
<h2 className="font-semibold text-gray-200">Trascrizione</h2>
<div>
<label className="label">Modello predefinito</label>
          <select
            className="input"
            value={cfg.default_model || 'small'}
            onChange={(e) => setCfg(c => ({ ...c, default_model: e.target.value }))}
          >
            {WHISPER_MODELS.map(model => (
              <option key={model.id} value={model.id}>{model.label}</option>
            ))}
          </select>
          <SpeakerAssignmentHint model={cfg.default_model} />
        </div>
        <details className="rounded-lg border border-white/10 p-3">
          <summary className="cursor-pointer text-sm text-gray-300">Avanzate: motore Whisper</summary>
          <label className="label mt-3">Motore per modelli Whisper</label>
          <select className="input" value={cfg.whisper_backend_preference || 'auto'}
            onChange={e => setCfg(c => ({ ...c, whisper_backend_preference: e.target.value }))}>
            <option value="auto">Automatico (consigliato)</option>
            <option value="whisper_cpp">whisper.cpp</option>
            <option value="faster_whisper">faster-whisper</option>
          </select>
          <p className="text-xs text-gray-400 mt-2">Sul tuo Mac whisper.cpp usa Metal ed è risultato più veloce nei test locali. faster-whisper usa CPU come alternativa. Qwen usa sempre MLX.</p>
        </details>
        <div>
          <label className="label">{cfg.default_model === 'qwen3-asr-1.7b' ? 'Tempi parola Qwen' : 'Profilo prestazioni Whisper'}</label>
          <select
            className="input"
            value={cfg.default_model === 'qwen3-asr-1.7b' && cfg.performance_profile !== 'quality' ? 'balanced' : cfg.performance_profile || 'balanced'}
            onChange={(e) => setCfg(c => ({ ...c, performance_profile: e.target.value }))}
          >
            {(cfg.default_model === 'qwen3-asr-1.7b' ? [
              { id: 'balanced', label: 'Senza allineamento parola', desc: 'salvo se diarizzazione Per parola' },
              { id: 'quality', label: 'Con allineamento parola', desc: 'il testo riconosciuto non cambia' },
            ] : PERFORMANCE_PROFILES).map(profile => (
              <option key={profile.id} value={profile.id}>
                {profile.label} - {profile.desc}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Diarization */}
      <div className="card p-6 space-y-4">
        <h2 className="font-semibold text-gray-200">Diarizzazione</h2>
        <label className="flex items-center justify-between cursor-pointer">
          <div>
            <p className="text-sm text-gray-300">Attiva diarizzazione speaker</p>
            <p className="text-xs text-gray-500 mt-0.5">
              Identifica automaticamente chi parla in ogni segmento. Richiede il token HuggingFace.
            </p>
          </div>
          <div
            onClick={() => setCfg(c => {
              const enabled = !c.diarization_enabled
              return { ...c, diarization_enabled: enabled, diarization_start: enabled ? 'auto' : 'off' }
            })}
            className={`relative w-11 h-6 rounded-full transition-colors flex-shrink-0 ${
              cfg.diarization_enabled ? 'bg-brand-600' : 'bg-gray-700'
            }`}
          >
            <div
              className={`absolute top-1 w-4 h-4 rounded-full bg-white shadow transition-all ${
                cfg.diarization_enabled ? 'left-6' : 'left-1'
              }`}
            />
          </div>
          </label>

          <div>
            <label className="label">Avvio diarizzazione</label>
            <select
              className="input"
              value={cfg.diarization_start || (cfg.diarization_enabled ? 'auto' : 'off')}
              onChange={(e) => setCfg(c => ({
                ...c,
                diarization_start: e.target.value,
                diarization_enabled: e.target.value !== 'off',
              }))}
            >
              {DIARIZATION_START_MODES.map(mode => (
                <option key={mode.id} value={mode.id}>
                  {mode.label} - {mode.desc}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="label">Device diarizzazione</label>
            <select
              className="input"
              value={cfg.diarization_device || 'auto'}
              onChange={(e) => setCfg(c => ({ ...c, diarization_device: e.target.value }))}
              disabled={(cfg.diarization_start || (cfg.diarization_enabled ? 'auto' : 'off')) === 'off'}
            >
              {DIARIZATION_DEVICES.map(device => (
                <option key={device.id} value={device.id}>
                  {device.label} - {device.desc}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="label">Modello diarizzazione</label>
            <select
            className="input"
            value={cfg.diarization_model || 'community-1'}
            onChange={(e) => setCfg(c => ({ ...c, diarization_model: e.target.value }))}
          >
            {(diarizers.length ? diarizers : [{id:'community-1',label:'Community-1',available:true},{id:'3.1',label:'Speaker diarization 3.1',available:true}]).map(d => <option key={d.id} value={d.id} disabled={!d.available}>{d.label}{!d.available ? ' · non disponibile' : ''}</option>)}
          </select>
          {diarizers.filter(d => d.reason).map(d => <p key={d.id} className="text-xs text-amber-300 mt-2">{d.label}: {d.reason}</p>)}
          {diarizers.some(d=>d.id==='nemotron-3'&&d.available)&&<p className="text-xs text-gray-400 mt-2">Nemotron sperimentale: 4 thread nativi, watchdog 4 GiB per worker completo; server/browser esclusi. Community-1 resta predefinito.</p>}
        </div>

        <div>
          <label className="label">Modalità automatica</label>
          <select
            className="input"
            value={cfg.diarization_mode || 'conservative'}
            onChange={(e) => setCfg(c => ({ ...c, diarization_mode: e.target.value }))}
          >
            <option value="conservative">Conservativa</option>
            <option value="balanced">Bilanciata</option>
          </select>
        </div>
      </div>

      <button onClick={handleSave} className="btn-primary">
        {saved ? <><CheckCircle size={16} /> Salvato!</> : <><Save size={16} /> Salva impostazioni</>}
      </button>
    </div>
  )
}
