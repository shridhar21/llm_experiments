import json,sys,csv,hashlib
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq
import numpy as np
from scipy.stats import t
from collections import defaultdict
root=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
out=root/'exports'
out.mkdir(exist_ok=True,parents=True)
fields=['latency_ms','ttft_ms','tpot_ms','prefill_ms','decode_ms','prefill_tps','decode_tps','isl','osl','gpu_j','net_gpu_j','peak_allocated']
fields.extend(['est_prefill_flops','est_decode_flops','est_total_flops'])
fields.extend(['deepspeed_prefill_flops','deepspeed_decode_flops','deepspeed_total_flops'])
summary=defaultdict(list)
fields.append('integrated_gpu_j')
host_fields=['cpu_user_ms','cpu_system_ms','cpu_time_ms','cpu_pct','host_window_s',
             'package_j','core_j','dram_j','package_w','through_first_token_j','after_first_token_j']
fields.extend(host_fields)
status_fields=['sensor_diagnostics','sensor_diagnostics','platform_energy_j','counter_status','through_first_token_status','after_first_token_status','power_status']
integer_fields=['counter_start_ns','counter_end_ns','counter_changes','power_changes',
                'rss_start_bytes','rss_end_bytes','vms_start_bytes','vms_end_bytes',
                'before_ns','after_ns','before_mw','after_mw','power_samples']
comparison=[]
matching={}
requests=set()
pairs=[]
def export(name,columns,rows):
    with (out/name).open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)

writers={}
started=set()
def append(name,data):
    if not data:return
    table=pa.Table.from_pylist(data)
    if name not in writers:
        nullable={'gpu_j','idle_w','net_gpu_j','gpu_co2_g','gap_ms','gpu_ms','forward_ms','first_visible_ms','tpot_ms','decode_tps','prefill_tps','prefill_ms','decode_ms'}
        nullable.update(('integrated_gpu_j','power_max_gap_ms'))
        nullable.update(host_fields)
        def dtype(f):
            if f.name in status_fields:return pa.string()
            if f.name=='power_under_1s':return pa.bool_()
            if f.name in nullable:return pa.float64()
            if pa.types.is_null(f.type):return pa.int64()
            return f.type
        schema=pa.schema([(f.name,dtype(f)) for f in table.schema])
        writers[name]=pq.ParquetWriter(out/(name+'.parquet'),schema)
    w=writers[name]
    table=table.select(w.schema.names).cast(w.schema)
    w.write_table(table)
    with (out/(name+'.csv')).open('a' if name in started else 'w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=w.schema.names)
        if name not in started:
            writer.writeheader()
            started.add(name)
        writer.writerows(table.to_pylist())
try:
    for folder in sorted(root.glob('*/*/r[0-9][0-9][0-9]')):
        batches=defaultdict(list)
        for p in sorted(folder.glob('*.json')):
            if p.name.endswith('.ops.json'):continue
            x=json.loads(p.read_text(encoding='utf8'))
            for field in fields:x.setdefault(field,None)
            x.pop('host_raw',None)
            for field in status_fields+integer_fields+['power_under_1s','power_max_gap_ms']:
                x.setdefault(field,None)
            requests.add(x['request'])
            key=(x['model'],x['qid'],x['round'])
            if x['mode'] in ('baseline','energy'):
                digest=hashlib.sha256(str((x['input_ids'],[v['id'] for v in x['tokens']])).encode()).digest()
                matching.setdefault(key,{})[x['mode']]=(digest,x['latency_ms'],x['request'])
            if x['mode']=='energy':
                counter,power=x['gpu_j'],x['integrated_gpu_j']
                delta=power-counter if None not in (power,counter) else None
                columns=['model','question','round','request','gpu_j','integrated_gpu_j',
                         'integrated_minus_counter_j','power_status','power_samples','power_max_gap_ms',
                         'sensor_diagnostics','platform_energy_j','counter_status','power_under_1s','counter_changes','power_changes',
                         'through_first_token_status','after_first_token_status',*host_fields]
                comparison.append({k:x.get(k) for k in columns})
                comparison[-1].update(question=x['qid'],integrated_minus_counter_j=delta)
            for phase in x['phases']:
                phase.setdefault('est_forward_flops',None)
                phase.setdefault('deepspeed_forward_flops',None)
            for token in x['tokens']:
                for field in ('est_forward_flops','est_projection_flops','est_mlp_flops','est_attention_flops','est_lm_head_flops','logits_positions'):
                    token.setdefault(field,None)
                token.setdefault('deepspeed_forward_flops',None)
            ids={k:x[k] for k in ('model','mode','qid','round','request')}
            for k in ('tokens','phases'):
                batches[k].extend({**ids,**v} for v in x.pop(k))
            for k in ('input_ids','history','prompt','answer','replay'):x.pop(k)
            batches['requests'].append(x)
            for k in fields:
                if x[k] is not None:summary[x['model'],x['mode'],x['qid'],k].append(x[k])
        for k,v in batches.items():append(k,v)
finally:
    for w in writers.values():w.close()
if comparison:
    export('energy_comparison.csv',columns,comparison)
    print('Paired readings including flagged windows:',sum(x['integrated_minus_counter_j'] is not None for x in comparison),'of',len(comparison))
    groups=[]
    for path in sorted(root.glob('*/energy/groups/*.json')):
        group=json.loads(path.read_text())
        if set(group['requests'])<=requests:
            group['requests']='|'.join(group['requests'])
            groups.append(group)
    export('energy_groups.csv',['model','qid','n','requests','same_tokens','gap_ms','start_ns','end_ns',
           'gpu_j','integrated_gpu_j','mean_gpu_j','mean_integrated_gpu_j',
           'counter_status','power_status','power_under_1s','power_max_gap_ms'],groups)
    for (model,qid,r),values in matching.items():
        if 'baseline' in values and 'energy' in values:
            a,b=values['baseline'],values['energy']
            pairs.append(dict(model=model,qid=qid,round=r,baseline=a[2],energy=b[2],same_tokens=a[0]==b[0],
                              baseline_ms=a[1],energy_ms=b[1],difference_ms=b[1]-a[1] if a[0]==b[0] else None))
    export('timing_pairs.csv',['model','qid','round','baseline','energy','same_tokens','baseline_ms','energy_ms','difference_ms'],pairs)
with (out/'question_summary.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['model','pass','question','metric','n','mean','sd','median','p95','p99','ci95_low','ci95_high'])
    for key,v in sorted(summary.items()):
        n=len(v)
        m=np.mean(v)
        sd=np.std(v,ddof=1) if n>1 else None
        half=t.ppf(.975,n-1)*sd/np.sqrt(n) if n>1 else None
        w.writerow([*key,n,m,sd,np.median(v),np.percentile(v,95) if n>=100 else None,np.percentile(v,99) if n>=100 else None,m-half if n>1 else None,m+half if n>1 else None])
print('Exported',len(summary),'metric groups to',out)


