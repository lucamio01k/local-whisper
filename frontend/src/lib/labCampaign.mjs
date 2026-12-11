export function campaignFromUrl(search = '') {
  const id = new URLSearchParams(search).get('campaign') || ''
  return /^[a-f0-9]{32}$/.test(id) ? id : ''
}

export function activePhase(campaign, selected = '') {
  const phases = campaign?.phases || []
  return phases.find(p => p.run_id === selected)
    || (['queued', 'running'].includes(campaign?.status) && phases.find(p => p.run_id === campaign.progress?.run_id))
    || (campaign?.status === 'running' && [...phases].reverse().find(p => p.number === campaign.progress?.phase))
    || phases.find(p => p.number === 3)
    || phases[0]
}

// Non-overlapping requests; late responses cannot update an unmounted view.
export function startPolling(load, accept, reject, clock = globalThis) {
  let stopped = false, loading = false
  const poll = async () => {
    if (stopped || loading) return
    loading = true
    try { const value = await load(); if (!stopped) accept(value) }
    catch (error) { if (!stopped) reject(error) }
    finally { loading = false }
  }
  void poll()
  const timer = clock.setInterval(poll, 3000)
  return () => { stopped = true; clock.clearInterval(timer) }
}

export function clockTime(seconds) {
  if (!Number.isFinite(seconds)) return '—'
  const value = Math.max(0, Math.floor(seconds))
  return `${Math.floor(value / 60)}m ${String(value % 60).padStart(2, '0')}s`
}
