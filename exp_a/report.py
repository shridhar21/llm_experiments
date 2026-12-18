import json,sys,csv
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq
import numpy as np
from scipy.stats import t
from collections import defaultdict
root=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
out=root/'exports'
out.mkdir(exist_ok=True,parents=True)
fields=['latency_ms','ttft_ms','tpot_ms','prefill_ms','decode_ms','prefill_tps','decode_tps','isl','osl','gpu_j','net_gpu_j','peak_allocated']
summary=defaultdict(list)
writers={}
def append(name,data):
    if not data:return
    table=pa.Table.from_pylist(data)
    if name not in writers:
        nullable={'gpu_j','idle_w','net_gpu_j','gpu_co2_g','gap_ms','gpu_ms','forward_ms','first_visible_ms','tpot_ms','decode_tps','prefill_tps','prefill_ms','decode_ms'}
        schema=pa.schema([(f.name,pa.float64() if f.name in nullable else pa.int64() if pa.types.is_null(f.type) else f.type) for f in table.schema])
        writers[name]=pq.ParquetWriter(out/(name+'.parquet'),schema)
    w=writers[name]
    w.write_table(table.cast(w.schema))
try:
    for folder in sorted(root.glob('*/*/r[0-9][0-9][0-9]')):
        batches=defaultdict(list)
        for p in sorted(folder.glob('*.json')):
            if p.name.endswith('.ops.json'):continue
            x=json.loads(p.read_text(encoding='utf8'))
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
