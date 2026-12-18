"""Export CUDA activities from Nsight Systems SQLite without aggregating overlaps."""
import sqlite3,csv,sys
from pathlib import Path
p=Path(sys.argv[1])
db=sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True)
for name in ['NVTX_EVENTS','CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_RUNTIME','StringIds']:
    if not db.execute('SELECT 1 FROM sqlite_master WHERE name=?',(name,)).fetchone():continue
    rows=db.execute('SELECT * FROM '+name)
    with p.with_suffix('.'+name+'.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow([x[0] for x in rows.description])
        writer.writerows(rows)
