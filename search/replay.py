"""Rebuild search state from active SQLite events, including retrospective clock fixes."""
from collections import defaultdict
from .city_clock import city_state
from .planner import plan
from .trajectories import Routes,posterior


def replay(log,graph,cams,tables,start,minute,seed=44,bank=None):
    events=log.active()
    frame=next((e['payload'] for e in reversed(events) if e['kind']=='frame'),{})
    routes=bank or Routes(graph,start,horizon=max(360,minute+90),seed=seed,bins=frame.get('capture_hour_bins'))
    by_id={c['cam_id']:c for c in cams}
    offsets={}
    blocked=set()
    windows=defaultdict(list)
    for e in events:
        k,c,p=e['kind'],e['cam_id'],e['payload']
        if k=='clock_ref':
            offsets[c]=p['offset_min']
        elif k in ('camera_offline','owner_refused'):
            blocked.add(c)
        elif k=='review_negative':
            windows[c].append((p['start_cam_clock'],p['end_cam_clock']))
    factors=[]
    for key,spans in windows.items():
        cam=by_id[key]
        if key not in blocked:
            factors.append(routes.review(cam,spans,lambda t: tables.pod(cam,t),offsets.get(key)))
    for e in events:
        if e['kind']=='confirm':
            c=by_id[e['cam_id']]
            p=e['payload']
            t=p['t_cam_clock']-offsets.get(c['cam_id'],0)
            s=city_state(t,c)
            lr=tables.likelihood(s['light'],p['height_px'],p['score'],frame.get('lookalike_share',0))
            if tables.placeholder and p.get('simulated'):
                lr=min(3,p['lr'])
            factors.append(routes.candidate(c['zone'],t-start,lr,c['clock_trust']=='unknown' and c['cam_id'] not in offsets))
    w=posterior(factors,len(routes.path))
    return dict(probabilities=dict(zip(routes.zones,routes.mass(w,minute))),
                actions=plan(routes,w,cams,tables,minute,blocked=blocked),placeholder=tables.placeholder)
