"""Supplement existing reports with explicit Apple rail accounting."""
import csv
import json
import sys
from pathlib import Path

def main():
    root=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
    columns=['model','mode','qid','round','request','latency_ms','isl','osl','apple_energy_status','apple_energy_scope']
    for domain in ('cpu','gpu','ane','combined'):
        columns += ['apple_'+domain+suffix for suffix in ('_j','_net_j','_co2_g','_coverage')]
    columns += ['apple_energy_json','apple_through_first_token_json','apple_after_first_token_json']
    rows=[]
    for path in sorted(root.glob('*/*/r[0-9][0-9][0-9]/*.json')):
        row=json.loads(path.read_text())
        if 'request' in row and 'apple_energy_json' in row:
            rows.append({k:row.get(k) for k in columns})
    output=root/'exports'
    output.mkdir(parents=True,exist_ok=True)
    with (output/'apple_energy_requests.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    group_rows=[]
    for path in sorted(root.glob('*/energy/groups/*.json')):
        row=json.loads(path.read_text())
        if 'apple_energy_json' in row:
            group_rows.append(dict(file=str(path),**{k:row.get(k) for k in ['qid','n','same_tokens','gap_ms','apple_energy_status','apple_energy_json']}))
    (output/'apple_energy_groups.json').write_text(json.dumps(group_rows,indent=2))
    print('Exported',len(rows),'Apple request rows and',len(group_rows),'group windows')

if __name__=='__main__': main()
