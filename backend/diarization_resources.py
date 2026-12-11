"""Sampled resource policy for native diarization and its complete worker tree."""
import os
import subprocess
import time
from backend.qwen_worker import process_memory_bytes

LIMIT_BYTES = 4 * 1024**3
INTERVAL = .25
THREADS = {'nemotron-3':4, 'community-1':2}


def policy(model):
    return {'threads':THREADS.get(model,2),'rss_gib':4,'memory_limit_bytes':LIMIT_BYTES,
            'monitor_interval_seconds':INTERVAL,'memory_scope':'worker_and_descendants',
            'tree_watchdog':True,'method':'summed_tree_rss_and_macos_physical_footprint',
            'limitation':'Sampled watchdog, not allocation quota; shared pages may be counted conservatively'}


def sample_tree(pid):
    try:
        result=subprocess.run(['ps','-axo','pid=,ppid=,rss='],capture_output=True,text=True,check=True,timeout=2)
        rows=[tuple(map(int,line.split())) for line in result.stdout.splitlines() if len(line.split())==3]
        if pid not in {p for p,_,_ in rows}:return {'pids':[], 'rss_bytes':None,'footprint_bytes':None,'complete':False}
        pids={pid}
        while True:
            added={p for p,parent,_ in rows if parent in pids}-pids
            if not added:break
            pids.update(added)
        footprints=[];missing=[]
        for p in pids:
            value=process_memory_bytes(p)
            if value is None:
                try:os.kill(p,0)
                except ProcessLookupError:continue  # Normal exit between samples.
                except PermissionError:pass
                missing.append(p)
            else:footprints.append(value)
        return {'pids':sorted(pids),'rss_bytes':sum(rss*1024 for p,_,rss in rows if p in pids),
                'footprint_bytes':sum(footprints) if not missing else None,'complete':not missing,
                'missing_pids':missing}
    except (OSError,ValueError,subprocess.SubprocessError):
        return {'pids':[pid],'rss_bytes':None,'footprint_bytes':None,'complete':False}


class ResourceError(RuntimeError):
    def __init__(self,reason,details):
        self.reason=reason;self.details=details
        super().__init__(reason+': '+str(details))


def preflight():
    sample=sample_tree(os.getpid())
    return {'available':sample['complete'] and sample['rss_bytes'] is not None and sample['footprint_bytes'] is not None,
            'method':policy('nemotron-3')['method'],'interval_seconds':INTERVAL}


class MemoryWatch:
    def __init__(self,resources=None):
        self.resources=resources or policy('nemotron-3')
        self.limit=self.resources.get('memory_limit_bytes',LIMIT_BYTES)
        self.missing=0;self.samples=0;self.complete_samples=0
        self.peak_rss=None;self.peak_footprint=None;self.last={}
        self.history=[];self.started=time.monotonic()

    def require_monitor(self):
        if not preflight()['available']:raise ResourceError('memory_monitor_unavailable',self.summary())

    def observe(self,pid):
        self.last=sample_tree(pid);self.samples+=1
        if self.resources.get('record_memory_series'):
            self.history.append({'seconds':time.monotonic()-self.started,'rss_bytes':self.last['rss_bytes'],'footprint_bytes':self.last['footprint_bytes']})
        for field,attr in [('rss_bytes','peak_rss'),('footprint_bytes','peak_footprint')]:
            value=self.last[field]
            if value is not None:setattr(self,attr,max(getattr(self,attr) or 0,value))
        if any(v is not None and v>self.limit for v in (self.last['rss_bytes'],self.last['footprint_bytes'])):
            raise ResourceError('memory_limit_exceeded',self.summary())
        if self.last['complete'] and self.last['rss_bytes'] is not None and self.last['footprint_bytes'] is not None:
            self.missing=0;self.complete_samples+=1
        else:self.missing+=1
        if self.missing>=3:raise ResourceError('memory_monitor_unavailable',self.summary())
        return self.last

    def summary(self):
        return {'memory_limit_bytes':self.limit,'peak_ram_bytes':self.peak_rss,
                'peak_footprint_bytes':self.peak_footprint,'memory_samples':self.samples,
                'memory_complete_samples':self.complete_samples,'resource_policy':self.resources,
                **({'memory_series':self.history} if self.resources.get('record_memory_series') else {})}
