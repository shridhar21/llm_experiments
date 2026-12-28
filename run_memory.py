"""Run from desktop instead of run.py to enable occupancy telemetry."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
import engine
from bank import ROOT
from memory_telemetry import Recorder


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('mode')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--model',default='qwen')
    args,_=p.parse_known_args()
    if args.mode not in ('baseline','energy'):
        raise SystemExit('Use run_memory.py only for baseline or energy. Other modes: use run.py.')
    cfg=json.loads((ROOT/'config.json').read_text())
    interval=cfg.get('memory_sample_ms',200)
    original=engine.infer
    def infer(model,tok,history,cfg,key,mode,monitor=None):
        # Preserve the existing warmup behavior and its timing procedure.
        if key=='warm': return original(model,tok,history,cfg,key,mode,monitor)
        recorder=Recorder(torch,model.device.type,interval)
        begin=time.perf_counter_ns()
        recorder.start()
        row=None
        try:
            row=original(model,tok,history,cfg,key,mode,monitor)
            return row
        finally:
            end=time.perf_counter_ns()
            recorder.close()
            start=row['start_ns'] if row else begin
            end=row['end_ns'] if row else end
            digest=hashlib.sha256(key.encode()).hexdigest()[:24]
            path=args.out/args.model/args.mode/'memory'/(digest+'.jsonl')
            report=recorder.save(path,key,start,end)
            if row is not None:
                row.update(memory_telemetry_version=1,memory_sample_ms=interval,
                    memory_summary_json=json.dumps(report),memory_trace_file=str(path),
                    memory_sample_count=report['sample_count'],memory_max_gap_ms=report['max_gap_ms'],
                    memory_telemetry_status='worker_error' if report['worker_error'] or report['worker_still_alive'] else
                    'no_in_window_samples' if not report['sample_count'] else 'collected',
                    ram_energy_j=None,ram_energy_status='unavailable: no independent DRAM energy source in configured collector')
                for field in ('rss_bytes','mps_tensor_bytes','mps_driver_bytes'):
                    row['memory_'+field+'_sampled_peak']=report[field]['max']
                row['memory_system_available_bytes_min']=report['system_available_bytes']['min']
                row['memory_swap_used_bytes_max']=report['swap_used_bytes']['max']
                row['memory_collection_scope']='same-process/system sampler; MPS and RSS overlap; not additive'
    engine.infer=infer
    import run
    run.main()

if __name__=='__main__': main()
