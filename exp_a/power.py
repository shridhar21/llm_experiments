"""Optional sampled power integration. Uses host intervals only."""
import json,sys,csv
from pathlib import Path
from collections import defaultdict
from bisect import bisect_left,bisect_right
from statistics import median

def integrate(ts,watts,a,b,maxgap):
    left=bisect_right(ts,a)-1
    right=bisect_left(ts,b)
    if left<0 or right>=len(ts) or right-left<4:return None
    j=0
    for i in range(left,right):
        t,u=ts[i:i+2]
        if u-t>maxgap or u<=t:return None
        x,y=max(t,a),min(u,b)
        j+=(y-x)*1e-9*(watts[i]+(watts[i+1]-watts[i])*((x+y)/2-t)/(u-t))
    return j

def main(root):
    with (root/'sampled_energy.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['request','host_interval','power_integral_j','median_poll_ms'])
        for file in root.glob('*/*/samples.jsonl'):
            streams=defaultdict(list)
            for line in file.open():
                x=json.loads(line)
                if x['request'] and x['request']!='idle' and x['power_mw'] is not None:
                    streams[x['request'].split('/')[0]].append((x['t_ns'],x['power_mw']/1000))
            for p in file.parent.glob('r*/*.json'):
                if p.name.endswith('.ops.json'):continue
                row=json.loads(p.read_text(encoding='utf8'))
                points=streams[row['request'].split('/')[0]]
                if len(points)<5:continue
                ts,watts=zip(*points)
                dt=median(b-a for a,b in zip(ts,ts[1:]))
                phases=[v for v in row['phases'] if v['phase']=='decode']
                intervals=[('request',row['start_ns'],row['end_ns'])]
                if phases:intervals.append(('decode_host_span',phases[0]['start_ns'],phases[-1]['end_ns']))
                for name,a,b in intervals:
                    w.writerow([row['request'],name,integrate(ts,watts,a,b,3*dt),dt/1e6])
if __name__=='__main__':main(Path(sys.argv[1]))
