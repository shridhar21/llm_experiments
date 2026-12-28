"""Lifecycle entry point. Requires the prior Apple and memory telemetry updates."""
import argparse
import csv
import hashlib
import json
import platform
import sys
import threading
import time
import uuid
from pathlib import Path
import psutil
from memory_telemetry import sample,FIELDS
from lifecycle_metrics import occupancy
now=time.perf_counter_ns

class Timeline:
    def __init__(self,interval):
        self.interval=interval
        self.lock=threading.Lock()
        self.rows=[];self.phases=[];self.requests=[];self.snapshots=[]
        self.name='pre_model_idle';self.since=now()
        self.stop=threading.Event();self.torch=None;self.device='cpu'
        self.proc=psutil.Process();self.errors=[]
    def mark(self,name):
        t=now()
        with self.lock:
            self.phases.append(dict(phase=self.name,start_ns=self.since,end_ns=t))
            self.name=name;self.since=t
    def point(self,label=None):
        row=sample(self.torch,self.device,self.proc)
        with self.lock: row['phase']=self.name;self.rows.append(row)
        if label:self.snapshots.append(dict(label=label,**row))
    def loop(self):
        while not self.stop.is_set():
            t=time.monotonic()
            try:self.point()
            except Exception as exc:self.errors.append(repr(exc))
            self.stop.wait(max(.001,self.interval/1000-(time.monotonic()-t)))
    def start(self):
        self.worker=threading.Thread(target=self.loop,daemon=True);self.worker.start()
    def finish(self):
        self.mark('closed');self.stop.set();self.worker.join(timeout=3)
        self.worker_alive=self.worker.is_alive()


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('mode');p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--model',default='qwen')
    args,_=p.parse_known_args()
    if args.mode not in ('baseline','energy'):raise SystemExit('Use only baseline or energy')
    cfg=json.loads(Path('config.json').read_text())
    interval=int(cfg.get('lifecycle_sample_ms',500))
    if interval<200:raise SystemExit('Use lifecycle_sample_ms >= 200')
    if platform.system()!='Darwin':raise SystemExit('This lifecycle adapter targets macOS')
    for name in ['apple_energy.py','run_memory.py','memory_telemetry.py']:
        if not Path(name).exists():raise SystemExit('Install previous update first: '+name)
    session=uuid.uuid4().hex
    folder=args.out/args.model/args.mode/'lifecycle'/session
    folder.mkdir(parents=True,exist_ok=False)
    import meters
    power_meta={'apple_sample_ms':cfg.get('apple_sample_ms',500)}
    meter=meters.ApplePower(power_meta) if args.mode=='energy' else None
    real_close=meter.close if meter else None
    original_open=meters.open_meter
    if meter:
        if not meter.read():
            real_close();raise RuntimeError('No lifecycle power data: '+json.dumps(power_meta))
        # Lease ONE collector to existing Monitor; lifecycle owns its final shutdown.
        meter.close=lambda:None
        def lease(meta):
            meta.update(power_meta)
            return meter
        meters.open_meter=lease
    tl=Timeline(interval);tl.start();failure=None;active_start=None;active_end=None
    try:
        time.sleep(float(cfg.get('lifecycle_pre_idle_seconds',10)))
        tl.point('pre_model_reference')
        tl.mark('runtime_import_and_setup');active_start=tl.since
        import torch
        tl.torch=torch
        import devices
        original_configure=devices.configure
        def configure(*a,**kw):
            result=original_configure(*a,**kw)
            tl.device=a[1]['device'];tl.point('after_device_configuration')
            return result
        devices.configure=configure
        import transformers
        def wrap_load(cls,phase,model=False):
            bound=cls.from_pretrained
            def wrapped(c,*a,**kw):
                tl.mark(phase)
                try:
                    obj=bound(*a,**kw)
                    tl.point('model_load_returned' if model else 'tokenizer_load_returned')
                    return obj
                finally:tl.mark('runtime_setup_or_gap')
            cls.from_pretrained=classmethod(wrapped)
        wrap_load(transformers.AutoTokenizer,'tokenizer_load')
        wrap_load(transformers.AutoModelForCausalLM,'model_load',True)
        gemma=getattr(transformers,'Gemma3ForConditionalGeneration',None)
        if gemma is not None:wrap_load(gemma,'model_load',True)
        import engine
        original_infer=engine.infer
        def infer(model,tok,history,cfg,key,mode,monitor=None):
            tl.mark('warmup' if key=='warm' else 'request_wrapper')
            try:
                row=original_infer(model,tok,history,cfg,key,mode,monitor)
                if key!='warm':
                    tl.requests.append(dict(request=key,qid=key.rsplit('/',1)[-1],
                        start_ns=row['start_ns'],end_ns=row['end_ns']))
                return row
            finally:tl.mark('runtime_setup_or_gap')
        engine.infer=infer
        import sensors
        original_idle=sensors.Monitor.idle
        def idle(self,name):
            tl.mark('calibration_'+name)
            try:return original_idle(self,name)
            finally:tl.mark('runtime_setup_or_gap')
        sensors.Monitor.idle=idle
        import run_memory
        run_memory.main()
        active_end=now()
        tl.mark('post_main_observation')
        time.sleep(float(cfg.get('lifecycle_post_seconds',5)))
        tl.point('before_process_exit_not_after_exit')
    except BaseException as exc:
        failure=repr(exc)
        if active_start is not None:active_end=now()
        raise
    finally:
        tl.finish()
        rows=list(tl.rows)
        phases=[]
        for phase in tl.phases:
            a,b=phase['start_ns'],phase['end_ns']
            entry=dict(phase,duration_s=(b-a)/1e9)
            for field in ('mps_tensor_bytes','mps_driver_bytes','rss_bytes','system_used_bytes'):
                entry[field+'_occupancy']=occupancy(rows,a,b,field,3*interval*1000000)
                vals=[r[field] for r in rows if a<=r['t_ns']<=b and r.get(field) is not None]
                entry[field+'_sampled_peak']=max(vals) if vals else None
            entry['energy']=meter.integrate(a,b) if meter else None
            phases.append(entry)
        with (folder/'samples.jsonl').open('w') as f:
            for row in rows:f.write(json.dumps(row)+'\n')
        (folder/'phases.json').write_text(json.dumps(phases,indent=2))
        ledger=[];session_energy=None;startup_energy=None
        if meter and active_start is not None and active_end is not None:
            session_energy=meter.integrate(active_start,active_end)
            if tl.requests:
                startup_energy=meter.integrate(active_start,tl.requests[0]['start_ns'])
                for request in tl.requests:
                    energy=meter.integrate(request['start_ns'],request['end_ns'])
                    ledger.append(dict(request,energy=energy))
        n=len(ledger)
        for domain in ('CPU','GPU','ANE','Combined'):
            total=session_energy['domains'][domain]['j'] if session_energy else None
            values=[r['energy']['domains'][domain]['j'] for r in ledger]
            overhead=total-sum(values) if failure is None and total is not None and n and all(v is not None for v in values) else None
            for row,value in zip(ledger,values):
                row[domain+'_gross_request_j']=value
                row[domain+'_allocated_nonrequest_j']=overhead/n if overhead is not None else None
                row[domain+'_session_amortized_j']=value+overhead/n if overhead is not None else None
        (folder/'request_allocation.json').write_text(json.dumps(ledger,indent=2))
        hashes={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in
                ['run_lifecycle.py','lifecycle_metrics.py','run_memory.py','memory_telemetry.py','run.py','engine.py','sensors.py','meters.py','apple_energy.py']}
        pre=next((x for x in tl.snapshots if x['label']=='pre_model_reference'),None)
        configured=next((x for x in tl.snapshots if x['label']=='after_device_configuration'),None)
        loaded=next((x for x in tl.snapshots if x['label']=='model_load_returned'),None)
        footprint={}
        if loaded:
            for field in ('rss_bytes','system_used_bytes','mps_tensor_bytes','mps_driver_bytes'):
                reference=configured if field.startswith('mps_') else pre
                before=reference.get(field) if reference else None
                after=loaded.get(field)
                footprint[field]={'before':before,'after_load_return':after,
                    'signed_delta':after-before if before is not None and after is not None else None,
                    'interpretation':'observed endpoint difference, not isolated physical model ownership'}
        residence=({field:occupancy(rows,loaded['t_ns'],active_end,field,3*interval*1000000)
                   for field in ('mps_tensor_bytes','mps_driver_bytes','rss_bytes')}
                   if loaded and active_end else {})
        meta=dict(loaded_footprint=footprint,loaded_to_main_return_occupancy=residence,config=cfg,mode=args.mode,model=args.model,complete=failure is None,failure=failure,
            active_start_ns=active_start,active_end_ns=active_end,power_meta=power_meta,
            active_session_energy=session_energy,startup_through_first_request_energy=startup_energy,
            snapshots=tl.snapshots,worker_errors=tl.errors,worker_still_alive=tl.worker_alive,
            measured_requests=len(tl.requests),source_sha256=hashes,
            allocation='equal nonrequest session energy per newly executed request; accounting choice, NOT measured per-request energy',
            active_boundary='after pre-model reference to run_memory.main return; includes imports/load/warmups/calibration/gaps/reporting',
            exclusions='model download, collector launch, pre-model reference, post-main observation, final summary writes and process-exit release',
            ram_energy_j=None,ram_energy_status='unavailable; occupancy-time is not electricity')
        (folder/'session.json').write_text(json.dumps(meta,indent=2))
        meters.open_meter=original_open
        if meter:
            meter.close=real_close;real_close()
        print('Lifecycle files:',folder)

if __name__=='__main__':main()
