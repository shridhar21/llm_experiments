"""Per-request sampled process/system/MPS occupancy. Not a DRAM energy meter."""
import json
import threading
import time
import psutil

now=time.perf_counter_ns
FIELDS=('rss_bytes','vms_bytes','system_available_bytes','system_used_bytes',
        'system_wired_bytes','swap_used_bytes','swap_total_bytes',
        'mps_tensor_bytes','mps_driver_bytes','mps_recommended_max_bytes')

def sample(torch,device,proc):
    row={'t_ns':now(),'errors':{}}
    for key in FIELDS: row[key]=None
    try:
        m=proc.memory_info()
        row.update(rss_bytes=m.rss,vms_bytes=m.vms)
    except Exception as exc: row['errors']['process']=repr(exc)
    try:
        m=psutil.virtual_memory()
        row.update(system_available_bytes=m.available,system_used_bytes=m.used,
                   system_wired_bytes=getattr(m,'wired',None))
    except Exception as exc: row['errors']['system']=repr(exc)
    try:
        m=psutil.swap_memory()
        row.update(swap_used_bytes=m.used,swap_total_bytes=m.total)
    except Exception as exc: row['errors']['swap']=repr(exc)
    if device=='mps':
        for field,api in [('mps_tensor_bytes','current_allocated_memory'),
                          ('mps_driver_bytes','driver_allocated_memory'),
                          ('mps_recommended_max_bytes','recommended_max_memory')]:
            try: row[field]=getattr(torch.mps,api)()
            except Exception as exc: row['errors'][field]=repr(exc)
    row['query_end_ns']=now()
    return row

def summarize(rows,start,end):
    selected=[r for r in rows if start<=r['t_ns']<=end]
    result={'sample_count':len(selected),'start_ns':start,'end_ns':end,
            'scope':'process RSS, system RAM/swap, process MPS allocations; overlapping accounting',
            'peaks':'sampled, not exact hardware high-water marks'}
    times=[start]+[r['t_ns'] for r in selected]+[end]
    result['max_gap_ms']=max((b-a)/1e6 for a,b in zip(times,times[1:]))
    for field in FIELDS:
        values=[r[field] for r in selected if r.get(field) is not None]
        result[field]={'min':min(values) if values else None,
                       'max':max(values) if values else None,
                       'first':values[0] if values else None,
                       'last':values[-1] if values else None,
                       'n':len(values)}
    result['errors']=[r['errors'] for r in selected if r.get('errors')]
    return result

class Recorder:
    def __init__(self,torch,device,interval_ms=200):
        if interval_ms<100: raise ValueError('Use memory interval >=100 ms initially')
        self.torch,self.device,self.interval_ms=torch,device,interval_ms
        self.proc=psutil.Process()
        self.rows=[]
        self.stop_event=threading.Event()
        self.error=None
    def loop(self):
        try:
            while not self.stop_event.is_set():
                start=time.monotonic()
                self.rows.append(sample(self.torch,self.device,self.proc))
                self.stop_event.wait(max(.001,self.interval_ms/1000-(time.monotonic()-start)))
        except Exception as exc: self.error=repr(exc)
    def start(self):
        self.before=sample(self.torch,self.device,self.proc)
        self.worker=threading.Thread(target=self.loop,daemon=True,name='memory-telemetry')
        self.worker.start()
    def close(self):
        self.stop_event.set()
        self.worker.join(timeout=3)
        self.worker_alive=self.worker.is_alive()
        # Do not make more driver calls if a telemetry driver query is stuck.
        self.after=sample(self.torch,self.device,self.proc) if not self.worker_alive else None
    def save(self,path,key,start,end):
        rows=list(self.rows)
        report=summarize(rows,start,end)
        report.update(interval_ms=self.interval_ms,request=key,before=self.before,after=self.after,
                      worker_error=self.error,worker_still_alive=self.worker_alive)
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',encoding='utf8') as f:
            f.write(json.dumps({'type':'summary',**report})+'\n')
            for row in rows:
                f.write(json.dumps({'type':'sample','request':key,**row})+'\n')
        return report
