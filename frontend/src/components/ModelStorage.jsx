import { useEffect, useState } from 'react'
import { HardDrive, Trash2, RefreshCw } from 'lucide-react'
import { fetchStorage, deleteStorageEntry } from '../api'

export function formatBytes(bytes) {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1).replace('.', ',')} GB`
  if (bytes >= 1024 ** 2) return `${Math.round(bytes / 1024 ** 2)} MB`
  return `${Math.max(1, Math.round(bytes / 1024))} KB`
}

export default function ModelStorage() {
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState('')

  function load() {
    setError('')
    fetchStorage().then(setData).catch(e => setError(e.message))
  }
  useEffect(load, [])

  async function remove(entry) {
    const note = entry.used_by_app ? "\nL'app lo riscaricherà la prossima volta che serve." : ''
    if (!window.confirm(`Eliminare "${entry.label}" (${formatBytes(entry.size_bytes)})?${note}`)) return
    setBusy(entry.id)
    try {
      await deleteStorageEntry(entry.id)
      load()
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy('')
    }
  }

  const entries = data ? [...data.entries].sort((a, b) => b.size_bytes - a.size_bytes) : []

  return (
    <div className="card p-6 space-y-4">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 className="font-semibold text-gray-200 flex items-center gap-2"><HardDrive size={16} /> Modelli scaricati</h2>
          <p className="text-sm text-gray-500 mt-1">
            {data ? `Occupano ${formatBytes(data.total_bytes)} in tutto.` : 'Calcolo spazio…'} Eliminando un modello liberi spazio; se lo usi di nuovo viene riscaricato.
          </p>
        </div>
        <button onClick={load} className="text-gray-500 hover:text-gray-300" title="Aggiorna"><RefreshCw size={16} /></button>
      </div>
      {error && <p className="text-xs text-red-400">{error}</p>}
      <ul className="divide-y divide-white/5">
        {entries.map(entry => (
          <li key={entry.id} className="py-2 flex items-center justify-between gap-3">
            <div className="min-w-0">
              <p className="text-sm text-gray-300 truncate">{entry.label}</p>
              <p className="text-xs text-gray-500">
                {entry.category}{entry.location === 'huggingface' ? ' · cache HuggingFace' : ''}{!entry.used_by_app ? ' · non usato dall’app' : ''}
              </p>
            </div>
            <div className="flex items-center gap-3 flex-shrink-0">
              <span className="text-sm text-gray-400 tabular-nums">{formatBytes(entry.size_bytes)}</span>
              <button onClick={() => remove(entry)} disabled={busy === entry.id}
                className="text-gray-500 hover:text-red-400 disabled:opacity-40" title="Elimina">
                <Trash2 size={16} />
              </button>
            </div>
          </li>
        ))}
        {data && !entries.length && <li className="py-2 text-sm text-gray-500">Nessun modello scaricato.</li>}
      </ul>
    </div>
  )
}
