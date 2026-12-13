import hashlib,json,warnings
from pathlib import Path
from bisect import bisect_right
import numpy as np
from .city_clock import city_state
from .belief import passage_detection


class Tables:
    def __init__(self,path=Path('contracts')):
        self.versions={}
        self.placeholder=False
        for name in ['pod_table','lr_table','conformal']:
            raw=(path/(name+'.json')).read_bytes()
            obj=json.loads(raw)
            self.versions[name]=hashlib.sha256(raw).hexdigest()
            if type(obj.get('placeholder')) is not bool:
                raise ValueError(f'{name}: placeholder must be a boolean')
            self.placeholder |= obj.get('placeholder',True)
            setattr(self,name,obj)
        self.assumptions=[]
        self.normalize()
        if self.assumptions:
            warnings.warn('; '.join(self.assumptions))
        self.validate()
        if self.placeholder:
            warnings.warn('PLACEHOLDER tables in use. Development only.')

    def normalize(self):
        heights=self.pod_table['height_bins_px']
        def fill(values,neutral):
            if None in values:
                self.assumptions.append('Empty calibration bin replaced with neutral evidence')
            return [neutral if x is None else x for x in values]
        lr=self.lr_table['lr']
        for regime,raw in list(lr.items()):
            converted={}
            for key,row in raw.items():
                lo=float(key.split('-')[0].rstrip('+'))
                if lo in converted:
                    raise ValueError('Duplicate height bin')
                converted[lo]=fill(row if row is not None else [None]*(len(self.lr_table['score_bins'])-1),1)
            lr[regime]={str(h):converted[h] for h in heights[:-1]}
        def interpolate(data):
            if 'dusk' not in data:
                self.assumptions.append('Dusk interpolated from day and night_colour')
                data['dusk']=((np.asarray(data['day'])+np.asarray(data['night_colour']))/2).tolist()
        for key in ('p_detect','p_recognise'):
            data=self.pod_table[key]
            for regime,row in data.items():
                data[regime]=fill(row,0)
            interpolate(data)
        if 'dusk' not in lr:
            self.assumptions.append('Dusk LR interpolated')
            lr['dusk']={h:((np.array(v)+lr['night_colour'][h])/2).tolist() for h,v in lr['day'].items()}
        interpolate(self.conformal['mean_list_size'])

    def validate(self):
        def check(values,n,upper=None):
            if len(values)!=n or not all(type(v) in (float,int) and np.isfinite(v)
                    and v>=0 and (upper is None or v<=upper) for v in values):
                raise ValueError("Invalid calibration values or dimensions")
        heights=self.pod_table['height_bins_px']
        scores=self.lr_table['score_bins']
        for bins in (heights,scores):
            if len(bins)<2 or not np.isfinite(bins).all() or not all(a<b for a,b in zip(bins,bins[1:])):
                raise ValueError('Bins must increase strictly')
        for name in ('clip','infrared_cap'):
            a,b=self.lr_table[name]
            if not 0<a<=1<=b or not np.isfinite(b):
                raise ValueError('Invalid likelihood bounds')
        for regime in ('day','dusk','night_colour','infrared'):
            for key in ('p_detect','p_recognise'):
                check(self.pod_table[key][regime],len(heights)-1,1)
            for h in heights[:-1]:
                check(self.lr_table['lr'][regime][str(h)],len(scores)-1)
            check([self.conformal['mean_list_size'][regime]],1)

    def pod(self,cam,t,strategy='ours',scale=1):
        regime=city_state(t,cam)['light']
        if not cam['online']:
            return 0
        light=regime if strategy=='ours' else 'day'
        p=passage_detection(self.pod_table,light,1.1*cam.get('px_per_m',cam['px_per_m_at_15m']),cam.get('in_view',.8))
        if strategy=='B2' and regime not in ('day','dusk'):
            p*=.5
        return min(1,p*scale)

    def likelihood(self,light,px,score,share=0):
        if light=='none':
            return 1
        table=self.lr_table
        bins=self.pod_table['height_bins_px']
        h=bins[min(len(bins)-2,max(0,bisect_right(bins,px)-1))]
        values=table['lr'][light][str(h)]
        lr=values[min(len(values)-1,max(0,bisect_right(table['score_bins'],score)-1))]
        a,b=table['infrared_cap'] if light=='infrared' else table['clip']
        return max(a,min(b,1/share if share else b,lr))


def travel(z,origin):
    x,y=map(int,z.split(':'))
    a,b=map(int,origin.split(':'))
    return int(np.ceil(np.hypot(x-a,y-b)*.75)) # 250m cells at 20km/h


def field_score(chance,eta,visibility,station):
    return chance*(1+.4*(visibility<.3)+.15*station)/(1+eta/15)


def review_score(prob,pod,left,cost,delay):
    return prob*pod*(1+60/left)/np.maximum(1,cost+delay)


def plan(bank,w,cams,tables,minute,origin=None,window=30,blocked=()):
    now=bank.start+minute
    origin=origin or bank.zones[bank.stations[0]]
    lo=max(0,minute-window)
    history=bank.path[:,lo:minute+1]
    ids=np.unique(history.astype('int64')+np.arange(len(w))[:,None]*len(bank.zones))
    p=np.bincount(ids%len(bank.zones),weights=w[ids//len(bank.zones)],minlength=len(bank.zones))
    # Each trajectory contributes unit mass across distinct mapped zones visited.
    mapped=ids[ids%len(bank.zones)!=len(bank.zones)-1]
    rows=mapped//len(bank.zones)
    visits=np.bincount(rows,minlength=len(w))
    reach=np.bincount(mapped%len(bank.zones),weights=w[rows]/visits[rows],minlength=len(bank.zones))
    order=np.argsort(-reach[:-1])
    keep=set(order[:np.searchsorted(np.cumsum(reach[order]),.95*reach.sum())+1])
    actions=[]
    visibility=np.zeros(len(p))
    for c in cams:
        idx=bank.index[c['zone']]
        state=city_state(now,c)
        if not c['online'] or c['cam_id'] in blocked:
            continue
        pod=tables.pod(c,now)
        if state['reachable']:
            visibility[idx]=max(visibility[idx],pod)
        if idx not in keep:
            continue
        left=c['retention_h'][0]*60-minute  # preserve from case start
        if left<=0:
            continue
        base=dict(target=c['cam_id'],zone=c['zone'],deadline=left,state='PROPOSED')
        actions.append(dict(base,kind='preserve',score=p[idx]/left))
        if not state['reachable'] or not pod:
            continue
        size=tables.conformal['mean_list_size'].get(state['light'],0)*state['crowd']
        cost=(minute-lo+size)/6
        rank=review_score(p[idx],pod,left,cost,c['access_delay_min'])
        actions.append(dict(base,kind='owner_query' if c['networked'] else 'footage_pull',cost=cost,score=rank))
    # Group destinations by arrival minute. Each route contributes at most once
    # to a zone during the team's visit, even when it stays for all ten minutes.
    by_eta={}
    for i in np.unique(bank.path[:,minute:]):
        if i<len(bank.zones)-1:
            by_eta.setdefault(travel(bank.zones[i],origin),[]).append(i)
    for eta,indices in by_eta.items():
        a=minute+eta
        if a>=bank.path.shape[1]:
            continue
        segment=bank.path[:,a:a+10]
        chance=np.zeros(len(p))
        for col in range(segment.shape[1]):
            seen=segment[:,col]
            fresh=(seen[:,None]!=segment[:,:col]).all(axis=1)
            chance+=np.bincount(seen[fresh],weights=w[fresh],minlength=len(p))
        for i in indices:
            z=bank.zones[i]
            score=field_score(chance[i],eta,visibility[i],i in bank.stations)
            if score:
                actions.append(dict(kind='field_check',target=z,zone=z,eta=eta,score=score,state='PROPOSED'))
    return sorted(actions,key=lambda a:-a['score'])
