import { test } from 'node:test'
import assert from 'node:assert/strict'
import { fetchHistory } from '../api.js'

test('history handles success, HTTP failure and timeout while clearing timers', async () => {
  const originalFetch = globalThis.fetch
  const originalTimeout = globalThis.setTimeout
  const originalClear = globalThis.clearTimeout
  let cleared = 0
  globalThis.clearTimeout = () => { cleared++ }
  try {
    globalThis.setTimeout = () => 42
    globalThis.fetch = async () => ({ ok: true, json: async () => [{ id: 'test' }] })
    assert.deepEqual(await fetchHistory(), [{ id: 'test' }])
    globalThis.fetch = async () => ({ ok: false })
    await assert.rejects(fetchHistory(), /Errore caricamento archivio/)
    globalThis.setTimeout = callback => { queueMicrotask(callback); return 42 }
    globalThis.fetch = async (_, { signal }) => new Promise((resolve, reject) => {
      signal.addEventListener('abort', () => reject(new Error('aborted')), { once: true })
    })
    await assert.rejects(fetchHistory(), /Archivio non risponde/)
    assert.equal(cleared, 3)
  } finally {
    globalThis.fetch = originalFetch
    globalThis.setTimeout = originalTimeout
    globalThis.clearTimeout = originalClear
  }
})
