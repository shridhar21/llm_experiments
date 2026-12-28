"""Occupancy-time integration. These are byte-seconds, not energy."""
def occupancy(rows,start,end,field,max_gap_ns):
    ordered=sorted((r['t_ns'],r.get(field)) for r in rows)
    area=covered=0
    for (a,x),(b,y) in zip(ordered,ordered[1:]):
        if x is None or y is None or b<=a or b-a>max_gap_ns: continue
        left,right=max(start,a),min(end,b)
        if right<=left: continue
        vl=x+(y-x)*(left-a)/(b-a)
        vr=x+(y-x)*(right-a)/(b-a)
        area+=(vl+vr)*.5*(right-left)/1e9
        covered+=right-left
    return {'gib_s_observed':area/2**30,'coverage':covered/(end-start) if end>start else 0,
            'meaning':'sampled occupancy-time, NOT joules; missing intervals not filled'}
