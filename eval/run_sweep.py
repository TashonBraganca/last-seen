"""Paired, coarse 10-minute development evaluation. One reviewer slot per person per tick."""
import argparse,json
from pathlib import Path
import numpy as np
from search.trajectories import Routes,posterior
from search.registry import load,registry
from search.planner import Tables,travel,field_score,review_score
from search.city_clock import city_state,altitude
from .episodes import DEV,HELD,EXPECTED,STRATEGIES


def wrong_drop(prior,updated):
    return (prior>=.01-1e-12) & (updated<.01-1e-12)


def cell(g,cams,tables,start,budget,n,seed,teams,banks=None):
    rng=np.random.default_rng(seed)
    if banks is None:
        banks=make_banks(g,start,n,seed)
    bank,actual=banks
    path=bank.path[:,30::10]
    truth=actual.path[:,30::10]
    z=len(bank.zones)-1
    ci=np.array([bank.index[c['zone']] for c in cams])
    costs=np.array([c['access_delay_min'] for c in cams])
    distance=np.array([travel(k,bank.zones[bank.stations[0]]) for k in bank.zones[:-1]])
    lookup={}
    def times(j):
        if j not in lookup:
            lookup[j]=np.array([travel(k,bank.zones[j]) for k in bank.zones[:-1]])
        return lookup[j]
    rolls=rng.random((n,36,len(cams)))
    contacts=rng.random((n,36,teams))
    alarms=rng.random(rolls.shape)
    retention=np.array([c['retention_h'][0]*60 for c in cams])
    station=np.isin(np.arange(z),bank.stations)
    ring=np.argsort(distance,kind='stable')
    setup=[]
    for step in range(36):
        t=start+step*10
        states=[city_state(t,c) for c in cams]
        access=np.array([s['reachable'] for s in states])
        fa=np.array([min(.95,.03*s['crowd']*(1+tables.conformal['mean_list_size'].get(s['light'],0))) for s in states])
        models={k:np.array([tables.pod(c,t,k) for c in cams]) for k in ['B1','B2','ours']}
        sizes=np.array([tables.conformal['mean_list_size'].get(s['light'],0)*s['crowd'] for s in states])
        lr=np.array([tables.likelihood(s['light'],1.1*c['px_per_m'],.83) for s,c in zip(states,cams)])
        setup.append((access,fa,models,altitude(t)<-6,sizes,lr))
    final_rolls=rng.random((n,teams))
    orders=[[] for _ in range(n)]
    results={}
    for strategy in STRATEGIES:
        rows=[]
        model=strategy if strategy in ('B1','B2') else 'B1' if strategy=='B0' else 'ours'
        scale={'low':.7,'high':1.3}.get(strategy,1)
        # Every episode with the same sequence of camera outcomes receives
        # the same policy. Evaluate that schedule once, then score contacts
        # separately using each episode's own path, alarms and contact rolls.
        remaining=np.arange(n)
        rows=np.zeros((n,5))
        while len(remaining):
            e=remaining[0]
            active=remaining.copy()
            contacts_at=np.full(n,361)
            errors=np.zeros(n,bool)
            alarms_seen=np.zeros(n)
            w=posterior([],len(path))
            loc=[bank.stations[0]]*teams
            eta=[0]*teams
            busy=np.zeros(budget,int)
            pending=[]
            order=[]
            previous={}
            ready=np.zeros(len(cams),int)
            closed=np.zeros(len(cams),bool)
            next_zone=0
            visited=np.zeros(z,int)
            before=w.copy()
            for j,(access,fa,models,dark,sizes,lr) in enumerate(setup):
                for due,idx,zone,hit,rate,match_lr,last in pending:
                    if due==j:
                        visit=path[:,idx]==zone
                        if last is not None and not hit:
                            visit=visit & (path[:,last]!=zone)
                        f=np.where(visit,match_lr if hit else 1-rate,1)
                        if hit:
                            before*=f
                            before/=before.sum()
                        w*=f
                        w/=w.sum()
                        if not np.isfinite(w).all() or abs(w.sum()-1)>1e-8:
                            raise ValueError('Weight gate')
                p=bank.mass(w,30+j*10)
                target=truth[e,j]
                actual_zone=truth[active,j]
                reference=bank.mass(before,30+j*10)
                errors[active] |= (actual_zone!=z) & wrong_drop(reference[actual_zone],p[actual_zone])
                rates=np.minimum(1,models[model]*scale)
                if strategy=='B0':
                    ranks=-distance[ci].astype(float)
                elif model=='ours':
                    left=retention-j*10
                    ranks=np.where(access & (left>0),review_score(p[ci],rates,np.maximum(1,left),(10+sizes)/6,costs),-np.inf)
                else:
                    ranks=p[ci]*models['B1']  # B2 discounts misses, not query priority
                closed &= ~access
                ranks[closed | (ready>j)]=-np.inf
                if strategy!='B0':
                    ranks[ranks<=0]=-np.inf
                for reviewer in np.flatnonzero(busy<=j):
                    c=int(np.argmax(ranks))
                    if not np.isfinite(ranks[c]):
                        break
                    ranks[c]=-np.inf
                    order.append(c)
                    ready[c]=j+3  # fresh 30-minute cooldown across all strategies
                    busy[reviewer]=j+1
                    if not access[c]:
                        closed[c]=True
                        continue
                    busy[reviewer]=j+int(np.ceil((costs[c]+(10+sizes[c])/6)/10))
                    ready[c]=max(ready[c],busy[reviewer])
                    last=previous.get(c)
                    previous[c]=j
                    fresh=last is None or truth[e,last]!=ci[c]
                    hit=fresh and ci[c]==target and rolls[e,j,c]<models['ours'][c]
                    hits=(truth[active,j]==ci[c]) & (rolls[active,j,c]<models['ours'][c])
                    if last is not None:
                        hits &= truth[active,last]!=ci[c]
                    active=active[hits==hit]
                    if not hit:
                        alarms_seen[active]+=alarms[active,j,c]<fa[c]
                    pending.append((busy[reviewer],j,ci[c],hit,rates[c],lr[c],last))
                visibility=np.zeros(z)
                np.maximum.at(visibility,ci,rates*access)
                assigned=[]
                for team in range(teams):
                    if eta[team]>j:
                        continue
                    if j>0:
                        matched=active[(truth[active,j]==loc[team]) & (contacts[active,j,team]<.55)]
                        contacts_at[matched]=np.minimum(contacts_at[matched],j*10)
                    dt=times(loc[team])
                    rank=p[:-1]/(1+dt/15)
                    if model=='ours':
                        rank=field_score(p[:-1],dt,visibility,station)
                    if strategy=='B2' and dark and team==0 and j%3==0:
                        rank=np.where(station,rank,-np.inf)
                    # A completed visit incurs a short cooldown before another check.
                    rank[visited>j]=-np.inf
                    rank[assigned]=-np.inf
                    if strategy=='B0':
                        dest=int(ring[next_zone%z])
                        next_zone+=1
                    else:
                        dest=int(np.argmax(rank))
                    visited[dest]=j+max(1,int(np.ceil(dt[dest]/10)))+2
                    assigned.append(dest)
                    order.append(-1-dest)
                    eta[team]=j+max(1,int(np.ceil(dt[dest]/10)))
                    loc[team]=dest
            for team in range(teams):
                if eta[team]==36:
                    matched=active[(truth[active,36]==loc[team]) & (final_rolls[active,team]<.55)]
                    contacts_at[matched]=np.minimum(contacts_at[matched],360)
            if strategy in STRATEGIES[:4]:
                for idx in active:
                    orders[idx].append(tuple(order))
            first=contacts_at[active]
            rows[active]=np.column_stack([first<=60,first<=120,first,errors[active],alarms_seen[active]/6])
            remaining=np.setdiff1d(remaining,active,assume_unique=True)
        results[strategy]=np.asarray(rows,float)
    different=np.mean([len(set(o))==4 for o in orders])
    collisions={f'{STRATEGIES[i]}/{STRATEGIES[k]}':sum(o[i]==o[k] for o in orders)
                for i in range(4) for k in range(i)}
    boot=rng.integers(n,size=(1000,n))
    summary={}
    for name,a in results.items():
        diff=a-results['B2']
        summary[name]=dict(contact60=a[:,0].mean(),contact120=a[:,1].mean(),
            contact_min=float(a[a[:,2]<=360,2].mean()) if (a[:,2]<=360).any() else None,
            wrong=a[:,3].mean(),false_per_hour=a[:,4].mean()/budget,
            delta120_B2=diff[:,1].mean(),ci95=np.quantile(diff[boot,1].mean(axis=1),[.025,.975]).tolist())
    return dict(start=start,reviewers=budget,identical_orders=collisions,distinct=different,metrics=summary)


def make_banks(g,start,n,seed):
    # Reporting delay is outside the six-hour response interval.
    return (Routes(g,start-30,horizon=390,seed=seed+1),
            Routes(g,start-30,n,horizon=390,seed=seed+2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--held',action='store_true')
    parser.add_argument('--episodes',type=int,default=5)
    parser.add_argument('--teams',type=int,choices=[1,2],default=1)
    args=parser.parse_args()
    g=load()
    tables=Tables()
    if args.held and (tables.placeholder or g['synthetic']):
        parser.error('Held-out sweep requires measured inputs and OSM')
    seed=HELD if args.held else DEV
    n=500 if args.held else args.episodes
    if n<1:
        parser.error('Positive episode count required')
    camera_seed=710 if not args.held else 87103
    cams=registry(g,seed=camera_seed)
    print(EXPECTED,flush=True)
    out=dict(expected=EXPECTED,placeholder=tables.placeholder,source=g['source'],versions=tables.versions,
             policy_version=2,assumptions=tables.assumptions,report_delay_min=30,camera_seed=camera_seed,episodes=n,seed=seed,teams=args.teams,development=not args.held,cells=[])
    folder=Path('results/search')
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/(('held' if args.held else 'dev')+str(args.teams)+'.json')
    for start in (1380,900,1110):
        banks=make_banks(g,start,n,seed)
        for reviewers in (2,1,4):
            c=cell(g,cams,tables,start,reviewers,n,seed,args.teams,banks)
            m=c['metrics']
            gap=m['ours']['contact120']-m['B1']['contact120']
            c['gates']=[]
            if c['distinct']<.9:
                c['gates'].append('action orders')
            if start==900 and abs(gap)>.02000001:
                c['gates'].append('daylight')
            if max(m['ours']['contact120']-m[k]['contact120'] for k in ('B0','B1','B2'))>.20000001:
                c['gates'].append('large gain')
            if start==1380 and reviewers==2:
                out['switch_to_perception']=bool(m['ours']['delta120_B2']<.03)
            out['cells'].append(c)
            dest.write_text(json.dumps(out,indent=2))
            print(start,reviewers,c['gates'],flush=True)
            if args.held and c['gates']:
                raise SystemExit('Stopped at sanity gate')
if __name__=='__main__':
    main()


