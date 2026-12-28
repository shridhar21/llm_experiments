import csv
import json
import sys
from pathlib import Path

def main():
    root=Path(sys.argv[1])
    columns=['model','mode','qid','round','request','latency_ms','isl','osl',
        'memory_telemetry_status','memory_sample_count','memory_max_gap_ms',
        'memory_rss_bytes_sampled_peak','memory_mps_tensor_bytes_sampled_peak',
        'memory_mps_driver_bytes_sampled_peak','memory_system_available_bytes_min',
        'memory_swap_used_bytes_max','rss_start_bytes','rss_end_bytes',
        'apple_cpu_j','apple_gpu_j','apple_ane_j','apple_combined_j','apple_energy_status',
        'ram_energy_j','ram_energy_status','memory_trace_file']
    rows=[]
    for path in sorted(root.glob('*/*/r[0-9][0-9][0-9]/*.json')):
        r=json.loads(path.read_text())
        if 'request' in r and 'memory_telemetry_version' in r:
            rows.append({k:r.get(k) for k in columns})
    target=root/'exports'
    target.mkdir(parents=True,exist_ok=True)
    with (target/'memory_energy_requests.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns)
        w.writeheader();w.writerows(rows)
    print('Exported',len(rows),'requests')
if __name__=='__main__': main()
