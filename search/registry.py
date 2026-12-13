"""Seeded synthetic cameras and synthetic walking grid for disconnected demos."""
import json, random, math
from pathlib import Path
from .corridor import build, node, edge


def grid():
    g=build(True)
    nodes=g['nodes']
    for s in g['stop_order']:
        c=nodes[s]
        def key(x,y):
            return s if x==y==0 else f'{s}/{x}/{y}'
        for x in range(-3,4):
            for y in range(-3,4):
                k=key(x,y)
                if k!=s:
                    nodes[k]=node(c['lat']+y*250/111320,c['lon']+x*250/105250)
                for i,j in [(x-1,y),(x,y-1)]:
                    if min(i,j)>=-3:
                        n=key(i,j)
                        g['edges'].extend([edge(k,n,250,'walk'),edge(n,k,250,'walk')])
    g['zones']={}
    for k,n in nodes.items():
        g['zones'].setdefault(n['zone'],[]).append(k)
    return g


def registry(g,count=360,seed=710,public_share=.10):
    r=random.Random(seed)
    sites=list(g['nodes'])
    r.shuffle(sites)
    cams=[]
    for i in range(count):
        public=i<round(count*public_share)
        k=g['stop_order'][i] if public and i<len(g['stop_order']) else sites[i%len(sites)]
        site=g['nodes'][k]
        owner=('railway' if site['station'] else 'traffic_police') if public else r.choice(['shop','housing','shop','mall'])
        fov=r.choice([85,100,110])
        mall=owner=='mall'
        width=r.choice([1280,1920,2560])
        distance=r.uniform(10,30) if public else r.uniform(6,22)
        night='infrared' if public else 'colour_lowlight' if mall else r.choice(['infrared','colour_lowlight','none'])
        retention=r.randint(72,120) if public else r.randint(6,60)
        cams.append(dict(cam_id=f'C{i:03}',node=k,zone=site['zone'],lat=site['lat'],lon=site['lon'],
          owner_type=owner,heading_deg=r.randrange(360),fov_deg=fov,networked=public or mall,
          night_mode=night,lit_street=owner in ('railway','mall') or (not public and r.random()<.5),
          resolution_px=width,distance_m=distance,in_view=.8 if owner=='railway' else .25 if public or mall else .15,
          px_per_m=width/(2*distance*math.tan(math.radians(fov/2))),
          px_per_m_at_15m=width/(30*math.tan(math.radians(fov/2))),access_hours=[9,22] if owner in ('shop','mall') else [0,24],
          retention_h=[retention,168 if public else 72],access_delay_min=1 if public else r.randint(5,40),
          clock_trust='synced' if public else 'unknown',online=public or r.random()>.08))
    return cams


def load():
    g=json.loads(Path('data/corridor.json').read_text(encoding='utf-8-sig'))
    return grid() if g['synthetic'] else g


if __name__=='__main__':
    g=load()
    Path('data/cameras.json').write_text(json.dumps(registry(g),indent=2))
    print(g['source'],len(g['zones']),'zones')
