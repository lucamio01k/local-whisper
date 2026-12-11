import test from 'node:test'
import assert from 'node:assert/strict'
import { build } from 'esbuild'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { activePhase, campaignFromUrl, startPolling } from './labCampaign.mjs'

test('URL selects campaign; explicit phase survives active progress and final defaults to evaluation', () => {
  const id = 'a'.repeat(32)
  assert.equal(campaignFromUrl(`?campaign=${id}`), id)
  assert.equal(campaignFromUrl('?campaign=bad'), '')
  const phases = [{ run_id: 'one', number: 1 }, { run_id: 'evaluation', number: 3 }, { run_id: 'optional', number: 4 }]
  const campaign = { phases, status: 'running', progress: { run_id: 'optional' } }
  assert.equal(activePhase(campaign).run_id, 'optional')
  assert.equal(activePhase(campaign, 'one').run_id, 'one')
  assert.equal(activePhase({ ...campaign, progress: { phase: 4 } }).run_id, 'optional')
  assert.equal(activePhase({ ...campaign, status: 'done' }).run_id, 'evaluation')
})

test('Polling refreshes every 3 seconds, prevents overlapping requests and discards late responses', async () => {
  let tick, cleared = false, resolve, calls = 0
  const values = []
  const clock = { setInterval(fn, ms) { assert.equal(ms, 3000); tick = fn; return 7 }, clearInterval(id) { assert.equal(id, 7); cleared = true } }
  const stop = startPolling(() => { calls++; return new Promise(done => { resolve = done }) }, value => values.push(value), assert.fail, clock)
  await tick(); assert.equal(calls, 1)
  resolve('first'); await Promise.resolve(); assert.deepEqual(values, ['first'])
  const pending = tick(); assert.equal(calls, 2)
  stop(); resolve('late'); await pending
  assert.deepEqual(values, ['first']); assert.equal(cleared, true)
})

test('Polling recovers from temporary errors and preserves active run refresh', async () => {
  let tick, calls = 0
  const values = [], errors = []
  const clock = { setInterval(fn) { tick = fn }, clearInterval() {} }
  const stop = startPolling(async () => { if (++calls === 1) throw new Error('offline'); return { results: [calls] } }, v => values.push(v), e => errors.push(e.message), clock)
  await Promise.resolve(); await tick(); stop()
  assert.deepEqual(errors, ['offline']); assert.deepEqual(values, [{ results: [2] }])
})

test('Campaign renders ready state, explicit actions and no inference on render', async () => {
  const require = createRequire(import.meta.url)
  const compiled = await build({ entryPoints: ['src/pages/LabCampaign.jsx'], bundle: true, platform: 'node', format: 'esm', write: false, jsx: 'automatic', external: ['react', 'react/jsx-runtime'] })
  const source = compiled.outputFiles[0].text.replace(/from "(react(?:\/jsx-runtime)?)"/g, (_match, module) => `from "${pathToFileURL(require.resolve(module))}"`)
  const originalFetch = globalThis.fetch
  let requests = 0
  globalThis.fetch = () => { requests++; throw new Error('Render must not issue requests') }
  try {
    const { default: LabCampaign } = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`)
    const ready = { id: 'a'.repeat(32), status: 'ready', phases: [], variants: ['baseline'], datasets: [], pipeline: {} }
    const html = renderToStaticMarkup(React.createElement(LabCampaign, { initialCampaigns: [ready] }))
    assert.match(html, /Pronta, non eseguita/)
    assert.match(html, /Prepara campagna senza inferenza/)
    assert.match(html, /Avvia benchmark reali/)
    assert.match(html, /Export JSON/)
    assert.equal(requests, 0)
    const running = renderToStaticMarkup(React.createElement(LabCampaign, { initialCampaigns: [{ ...ready, status: 'running' }] }))
    assert.match(running, /Annulla campagna/)
    assert.match(running, /budget residuo/)
    assert.match(running, /clip abbinati/)
    assert.match(running, /percentuale non disponibile/)
    assert.doesNotMatch(running, /Avvia benchmark reali/)
  } finally { globalThis.fetch = originalFetch }
})

test('ASR campaign renders absent metrics, shared coverage and optional offline skip without requests', async () => {
  const require = createRequire(import.meta.url)
  const compiled = await build({ entryPoints: ['src/pages/LabCampaign.jsx'], bundle: true, platform: 'node', format: 'esm', write: false, jsx: 'automatic', external: ['react', 'react/jsx-runtime'] })
  const source = compiled.outputFiles[0].text.replace(/from "(react(?:\/jsx-runtime)?)"/g, (_match, module) => `from "${pathToFileURL(require.resolve(module))}"`)
  const { default: LabCampaign } = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`)
  const originalFetch = globalThis.fetch
  let requests = 0
  globalThis.fetch = () => { requests++; throw new Error('No inference on render') }
  try {
    const campaign = { id: 'b'.repeat(32), name: 'asr-comparison-en', status: 'ready', phases: [], variants: ['baseline'], datasets: [], pipeline: {},
      asr_configurations: [{ id: 'turbo' }, { id: 'qwen' }], asr_availability: { qwen: { available: false, reason: 'offline absent' } },
      asr_comparison: { evaluation: { paired_ids: [], rows: [], aggregates: [{ asr_id: 'turbo', channel: 'all', clips: 0, wer: null, wder: null, der: null, total_seconds: 0, peak_ram_bytes: 0 }] } } }
    const html = renderToStaticMarkup(React.createElement(LabCampaign, { initialCampaigns: [campaign] }))
    assert.match(html, /Confronto ASR e attribuzione/)
    assert.match(html, /qwen.*saltato.*offline absent/)
    assert.match(html, /WDER comune/)
    assert.match(html, /timestamp_coverage/)
    assert.doesNotMatch(html, /NaN|0\.00%/)
    const audit = renderToStaticMarkup(React.createElement(LabCampaign, { initialCampaigns: [{ ...campaign, asr_audit: { status: 'unavailable' } }] }))
    assert.match(audit, /non eseguito: controllo per parola non valutabile/)
    assert.match(audit, /Nessuna conclusione sul beneficio Laya/)
    assert.equal(requests, 0)
  } finally { globalThis.fetch = originalFetch }
})

test('Diarizer campaign renders absent metrics and preparation without requests', async () => {
  const require = createRequire(import.meta.url)
  const compiled = await build({ entryPoints: ['src/pages/LabCampaign.jsx'], bundle: true, platform: 'node', format: 'esm', write: false, jsx: 'automatic', external: ['react', 'react/jsx-runtime'] })
  const source = compiled.outputFiles[0].text.replace(/from "(react(?:\/jsx-runtime)?)"/g, (_match, module) => `from "${pathToFileURL(require.resolve(module))}"`)
  const { default: LabCampaign } = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`)
  const originalFetch=globalThis.fetch
  let requests=0
  globalThis.fetch=()=>{ requests++;throw new Error('No requests on render') }
  try {
    const campaign={id:'d'.repeat(32),name:'diarization-comparison-en',status:'ready',datasets:[],phases:[],variants:['segments','words'],pipeline:{},assignment_results:[],diarization_comparison:{native:[],assignment:[],assessment:[]}}
    const html=renderToStaticMarkup(React.createElement(LabCampaign,{initialCampaigns:[campaign]}))
    assert.match(html,/Confronto diarizzatori/);assert.match(html,/massimo 30 minuti/)
    assert.match(html,/tempi validi/);assert.match(html,/ES2002 train/)
    assert.doesNotMatch(html,/NaN|0\.00%/);assert.equal(requests,0)
  } finally {globalThis.fetch=originalFetch}
})

test('Followup prepares explicitly and renders empty phases without inference', async () => {
  const require = createRequire(import.meta.url)
  const compiled = await build({ entryPoints: ['src/pages/LabCampaign.jsx'], bundle: true, platform: 'node', format: 'esm', write: false, jsx: 'automatic', external: ['react', 'react/jsx-runtime'] })
  const source = compiled.outputFiles[0].text.replace(/from "(react(?:\/jsx-runtime)?)"/g, (_match, module) => `from "${pathToFileURL(require.resolve(module))}"`)
  const { default: Component } = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`)
  const record = { id:'f'.repeat(32),name:'speaker-assignment-followup-en',status:'ready',phases:[],variants:[],datasets:[],pipeline:{},replay_results:[],assignment_results:[],turn_results:[],followup_comparison:[] }
  const original = globalThis.fetch
  globalThis.fetch = () => { throw new Error('Render must not start requests') }
  try {
    const html=renderToStaticMarkup(React.createElement(Component,{initialCampaigns:[record]}))
    assert.match(html,/Parole Qwen/);assert.match(html,/parola precedente/);assert.match(html,/Audio continuo/);assert.match(html,/100 MB/)
  } finally { globalThis.fetch=original }
})
