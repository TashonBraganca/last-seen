"""Route bank. Matrix rows hold zone indices for each minute after the search starts."""
from collections import defaultdict
import random, heapq
import numpy as np
from .city_clock import departure


def posterior(factors,n):
    w=np.full(n,1/n)
    for f in factors:
        if np.all(f==1):
            continue
        w*=f
        if not np.isfinite(w).all() or w.min()<0 or w.sum()<=0:
            raise ValueError('Invalid posterior')
        w/=w.sum()
        assert abs(w.sum()-1)<1e-8
    return w


def coverage(t,windows,offset=None):
    if offset is not None:
        return float(any(a<=t+offset<=b for a,b in windows))
    spans=[]
    for a,b in sorted(windows):
        if b<a:
            raise ValueError('Reversed review window')
        if spans and a<=spans[-1][1]:
            spans[-1]=(spans[-1][0],max(b,spans[-1][1]))
        else:
            spans.append((a,b))
    def mass(limit):
        return sum(max(0,min(b,t+limit)-max(a,t-limit)) for a,b in spans)/(2*limit)
    return sum(p*mass(r) for p,r in [(.60,5),(.25,60),(.10,360),(.05,720)])


def resample(w,rng):
    if 1/(w@w)>=len(w)/2:
        return np.arange(len(w)),w
    indices=np.searchsorted(w.cumsum(),(np.arange(len(w))+rng.random())/len(w))
    return indices.clip(0,len(w)-1),np.full(len(w),1/len(w))


class Routes:
    def __init__(self,g,start,n=5000,horizon=360,seed=44,bins=None,wrong=.075,priors=(.35,.2,.25,.1,.1)):
        self.start=start
        self.zones=list(g['zones'])+['outside']
        self.index={z:i for i,z in enumerate(self.zones)}
        nodes=g['nodes']
        zid={k:self.index[v['zone']] for k,v in nodes.items()}
        stops=g['stop_order']
        self.stations=[zid[k] for k in stops]
        walk=defaultdict(list)
        rail={}
        for e in g['edges']:
            a,b=e['from'],e['to']
            if e['mode']=='rail':
                rail[a,b]=max(1,round(e['travel_min']))
            else:
                walk[a].append((b,e['length_m']))
        # Sample destinations on the outer part of the reachable walking network.
        # Each tree is shared by every route departing that station.
        trees={}
        def trip(root):
            if root not in trees:
                dist={root:0}
                parent={}
                queue=[(0,root)]
                while queue:
                    d,u=heapq.heappop(queue)
                    if d!=dist[u]:
                        continue
                    for v,length in walk[u]:
                        if d+length<dist.get(v,float('inf')) and d+length<=5500:
                            dist[v]=d+length
                            parent[v]=(u,length)
                            heapq.heappush(queue,(d+length,v))
                radius=min(2500,max(dist.values())*.75)
                targets=[u for u,d in dist.items() if d>=radius]
                trees[root]=parent,targets
            parent,targets=trees[root]
            v=r.choice(targets)
            steps=[]
            while v!=root:
                prev,length=parent[v]
                steps.append((v,length))
                v=prev
            return reversed(steps)
        # Collapse short OSM geometry edges into legs to the next junction.
        legs={}
        def options_at(origin):
            if origin not in legs:
                choices=[]
                for v,length in walk[origin]:
                    prev=origin
                    for _ in range(100):
                        if length>=150 or len(walk[v])!=2:
                            break
                        a,b=walk[v]
                        dest,cost=b if a[0]==prev else a
                        if dest==prev or dest==origin:
                            break
                        prev,v=v,dest
                        length+=cost
                    choices.append((v,length))
                legs[origin]=choices
            return legs[origin]
        r=random.Random(seed)
        self.path=np.full((n,horizon+1),len(self.zones)-1,dtype=np.int32)
        self.wrong=np.zeros(n,bool)
        self.mode=[]
        self.capture=[]
        for i,row in enumerate(self.path):
            mode=r.choices(['alone','adult','rail','road','shelter'],priors)[0]
            self.mode.append(mode)
            k=stops[0]
            self.wrong[i]=r.random()<wrong
            if self.wrong[i]:
                k=r.choice(stops[1:3])
            t=0
            if bins:
                lo,hi,_=r.choices(bins,[b[2] for b in bins])[0]
                t=int(r.uniform(lo,hi)*60)-start
                t=(t+720)%1440-720
            self.capture.append(start+t)
            def stay(duration):
                nonlocal t
                row[max(0,t):max(0,t+duration)]=zid[k]
                t+=duration
            if mode=='shelter':
                stay(horizon+1-t)
                continue
            if mode=='road':
                stay(r.randint(2,12))
                continue
            if mode=='rail':
                j=stops.index(k)
                stay(departure(start+t+r.randint(2,12))-start-t)
                end=r.choice([x for x in range(len(stops)) if x!=j])
                step=1 if end>j else -1
                for index in range(j+step,end+step,step):
                    dest=stops[index]
                    t+=rail[k,dest]
                    k=dest
                    stay(2)
            speed=r.uniform(2.5,3.5) if mode=='alone' else r.uniform(4,5)
            # Accumulate fractional travel time to avoid rounding every short OSM edge up.
            clock=float(t)
            for target,metres in trip(k):
                if t>horizon:
                    break
                clock+=metres*.06/speed
                if mode=='alone' and r.random()<min(1,metres/700):
                    clock+=r.randint(2,8)
                stay(round(clock)-t)
                k=target
            if t<=horizon:
                # Pause at the destination, then explore adjacent streets without
                # immediate reversals except at dead ends. Only shelter stays put.
                local=random.Random(seed*1000003+i)
                stay(local.randint(5,30))
                clock=float(t)
                prev=None
                while t<=horizon:
                    options=options_at(k)
                    if not options:
                        stay(horizon+1-t)
                        break
                    target,metres=local.choice(options)
                    if target==prev and len(options)>1:
                        target,metres=local.choice([e for e in options if e[0]!=prev] or options)
                    clock+=max(.25,metres*.06/speed)
                    if mode=='alone' and local.random()<min(1,metres/700):
                        clock+=local.randint(2,8)
                    new_t=round(clock)
                    if new_t>t:
                        stay(new_t-t)
                    prev,k=k,target

    def mass(self,w,minute):
        return np.bincount(self.path[:,minute],weights=w,minlength=len(self.zones))

    def review(self,cam,windows,pod,offset=None):
        """One factor per contiguous visit. Supply all windows for this camera together."""
        if not cam['online'] or not windows:
            return np.ones(len(self.path))
        if offset is None and cam['clock_trust']=='synced':
            offset=0
        # Collapse overlapping reviews. A stay spanning several windows is one
        # observation. Merge brief zone exits (<=3 minutes) into that passage.
        spans=[]
        for a,b in sorted(windows):
            if b<a:
                raise ValueError('Reversed review window')
            if spans and a<=spans[-1][1]:
                spans[-1]=(spans[-1][0],max(b,spans[-1][1]))
            else:
                spans.append((a,b))
        rows,minutes=np.nonzero(self.path==self.index[cam['zone']])
        factors=np.ones(len(self.path))
        if not len(rows):
            return factors
        starts=np.flatnonzero(np.r_[True,(np.diff(rows)!=0)|(np.diff(minutes)>4)])
        scale=np.array([pod(self.start+m)*coverage(self.start+m,spans,offset)
                        for m in range(self.path.shape[1])])
        peak=np.maximum.reduceat(scale[minutes],starts)
        np.multiply.at(factors,rows[starts],1-peak)
        return factors

    def candidate(self,zone,minute,lr,unknown=False):
        distance=np.abs(np.arange(self.path.shape[1])-minute)
        kernel=np.exp(-.5*(distance/2)**2)
        if unknown:
            kernel=sum(p*np.exp(-.5*(distance/sigma)**2)
                       for p,sigma in ((.6,5),(.25,60),(.1,360),(.05,720)))
        return 1+(lr-1)*np.max((self.path==self.index[zone])*kernel,axis=1)
