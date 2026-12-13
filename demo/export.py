"""Offline, single-file replay. No footage or identifying information is exported."""
import json
from pathlib import Path
import numpy as np
from search.registry import load,registry
from search.city_clock import city_state
from search.planner import plan,Tables
from search.trajectories import Routes,posterior


def map_data(g,cams):
    anchors=[dict(name=g['nodes'][k]['station'],zone=g['nodes'][k]['zone']) for k in g['stop_order']]
    data=dict(source=g['source'],stations=anchors,
              cams=[[c['cam_id'],c['zone']] for c in cams])
    if not g['synthetic']:
        def coord(k):
            v=g['nodes'][k]
            return f"{53+((v['lon']-73)*421.027-17.5)*8.25:.1f},{233-((v['lat']-19)*445.28-83.5)*6.4:.1f}"
        data['streets']=''.join('M'+coord(e['from'])+'L'+coord(e['to']) for e in g['edges']
            if e['mode']=='walk' and e['from']<e['to'])
    return data


def export():
    g=load()
    tables=Tables()
    cams=registry(g)
    bank=Routes(g,900,horizon=720)
    # Illustrative case: a field check has already cleared Diva at 23:00.
    zone='24:86' if '24:86' in g['zones'] else bank.zones[bank.stations[0]]
    node=g['zones'][zone][0]
    shop=dict(cams[0],cam_id='IR-07',owner_type='shop',night_mode='infrared',
              online=True,lit_street=False,clock_trust='synced',networked=False,
              access_hours=[9,22],zone=zone,node=node,in_view=.8,px_per_m=110/1.1)
    cams.append(shop)
    # Already preserved clip supplied by the shop before closure. Review at 23:00.
    shop['access_hours']=[9,24]
    data=map_data(g,cams)
    data.update(steps=[],placeholder=tables.placeholder,versions=tables.versions)
    anchors=data['stations']
    prior=posterior([],len(bank.path))
    reviewed=bank.path[:,480]==bank.index[zone]
    for minute in range(0,661,30):
        now=900+minute
        states=[]
        for c in cams:
            s=city_state(now,c)
            states.append('offline' if not c['online'] else 'closed' if not s['reachable'] else s['light'])
        step=dict(now=now,states=states,light=states[-1],modes={})
        for mode in ['unknown','ours','fixed','wrong','confirm']:
            if minute<480 and mode in ('ours','fixed'):
                continue
            p=tables.pod(shop,1380,'B1' if mode=='fixed' else 'ours') if minute>=480 and mode in ('ours','fixed') else 0
            factor=1-p*reviewed
            if minute>=480:
                factor[bank.path[:,480]==bank.stations[0]]=0
            if mode=='wrong':
                factor=bank.wrong.astype(float)
            if mode=='confirm':
                factor=bank.candidate(anchors[1]['zone'],minute,3)
            w=posterior([factor],len(prior))
            mass=bank.mass(w,minute)
            actions=plan(bank,w,cams,tables,minute)
            top=[]
            for kind in ['field_check','footage_pull','owner_query','preserve']:
                group=[a for a in actions if a['kind']==kind]
                top.extend(group[:3])
            step['modes'][mode]=dict(pod=p,prob={z:round(v,6) for z,v in zip(bank.zones,mass) if v},
                                    tasks=top,count=len(actions))
        data['steps'].append(step)
    for sweep in (Path('results/search/held1.json'),Path('results/search/dev1.json')):
        if not sweep.exists():
            continue
        result=json.loads(sweep.read_text())
        if (result['versions']==tables.versions and result['source']==g['source']
                and len(result['cells'])==9 and result.get('policy_version')==2
                and (result['development'] or not any(c['gates'] for c in result['cells']))):
            data['results']=result
            break
    data['curves']={k:[round(a*b,4) for a,b in zip(v,tables.pod_table['p_recognise'][k])]
                    for k,v in tables.pod_table['p_detect'].items()}
    data['bins']=tables.pod_table['height_bins_px'][:-1]
    return data


if __name__=='__main__':
    folder=Path('demo')
    data=export()
    (folder/'scenario.json').write_text(json.dumps(data),encoding='utf8')
    (folder/'index.html').write_text((folder/'template.html').read_text(encoding='utf8').replace(
        '__SCENARIO__',json.dumps(data).replace('<',r'\u003c')),encoding='utf8')
    print(len(data['steps']),'steps exported')
