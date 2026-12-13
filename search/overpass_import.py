"""Import raw Overpass JSON without OSMnx. Run from last-seen."""
import json, sys, math, heapq, hashlib
from collections import defaultdict
from pathlib import Path
from .corridor import STATIONS, station_key, node, edge


def distance(a,b):
    return math.hypot((a[0]-b[0])*111320,(a[1]-b[1])*105130)


def distances(graph,start):
    d={start:0}
    queue=[(0,start)]
    while queue:
        cost,i=heapq.heappop(queue)
        if cost>d[i]:
            continue
        for j,m in graph[i].items():
            if cost+m<d.get(j,math.inf):
                d[j]=cost+m
                heapq.heappush(queue,(cost+m,j))
    return d


def parse(source):
    raw=source.read_bytes()
    data=json.loads(raw)
    if data.get('remark'):
        raise ValueError(data['remark'])
    points={}
    stations={}
    roads=[]
    rails=[]
    for e in data['elements']:
        tags=e.get('tags',{})
        if e['type']=='node':
            points[e['id']]=(e['lat'],e['lon'])
            if tags.get('railway')=='station':
                stations[e['id']]=tags.get('name:en',tags.get('name',''))
        elif e['type']=='way':
            if tags.get('railway')=='rail':
                rails.append(e['nodes'])
            elif 'highway' in tags and tags.get('area')!='yes' and tags.get('access')!='no':
                roads.append(e['nodes'])
    print(len(points),len(roads),len(rails),[(i,s,points[i]) for i,s in stations.items()])
    return points,stations,roads,rails,dict(sha256=hashlib.sha256(raw).hexdigest(),
        timestamp=data.get('osm3s',{}).get('timestamp_osm_base'))


def network(ways,points,allowed=None):
    graph=defaultdict(dict)
    for way in ways:
        for i,j in zip(way,way[1:]):
            if allowed is not None and (i not in allowed or j not in allowed):
                continue
            d=distance(points[i],points[j])
            if d>0:
                graph[i][j]=graph[j][i]=d
    return graph


def build_extract(source):
    points,stations,roads,rails,meta=parse(source)
    ids=[]
    for name,lat,lon in STATIONS:
        candidates=[i for i,s in stations.items() if s.removesuffix(' Junction').replace('Ambarnath','Ambernath')==name]
        i=min(candidates,key=lambda j:distance((lat,lon),points[j]))
        if distance((lat,lon),points[i])>1100:
            raise ValueError(name)
        ids.append(i)
    tracks=network(rails,points)
    def nearest(i,graph):
        return min(graph,key=lambda j:distance(points[i],points[j]))
    stops=[nearest(i,tracks) for i in ids]
    # Anchor both halves at Kalyan Junction so a bypass cannot skip it.
    def segment(a,b):
        dist=distances(tracks,a)
        path=[b]
        while path[-1]!=a:
            j=path[-1]
            path.append(min(tracks[j],key=lambda i:dist[i]+tracks[j][i]))
        return path[::-1]
    line=segment(stops[0],stops[4])[:-1]+segment(stops[4],stops[-1])
    along=[0]
    for a,b in zip(line,line[1:]):
        along.append(along[-1]+tracks[a][b])
    stops=[nearest(i,line) for i in ids]
    print('Rail snaps', [round(distance(points[i],points[j])) for i,j in zip(ids,stops)])
    chain=[along[line.index(j)] for j in stops]
    print('Track metres from Diva',list(map(round,chain)))
    if any(b<=a for a,b in zip(chain,chain[1:])):
        raise ValueError('Station order or connectivity')
    allowed={i for i,p in points.items() if any(distance(p,points[j])<=2000 for j in ids)}
    walk=network(roads,points,allowed)
    # Drop isolated fragments and snap stations to substantial walking components.
    unseen=set(walk)
    large=set()
    while unseen:
        comp=distances(walk,next(iter(unseen)))
        unseen.difference_update(comp)
        if len(comp)>=100:
            large.update(comp)
    entries=[nearest(i,large) for i in ids]
    connected=set()
    for i in entries:
        if i not in connected:
            connected.update(distances(walk,i))
    nodes={}
    edges=[]
    keys=[station_key(s[0]) for s in STATIONS]
    def pair(a,b,length,mode):
        edges.extend([edge(a,b,length,mode),edge(b,a,length,mode)])
    for j,(i,k,w) in enumerate(zip(ids,keys,entries)):
        nodes[k]=node(*points[i],STATIONS[j][0])
        gap=distance(points[i],points[w])
        print(k,'walking connector',round(gap),'m')
        if gap>500 or distance(points[i],points[stops[j]])>250:
            raise ValueError('Excessive snap distance')
        pair(k,f'walk:{w}',gap,'walk')
        if j:
            length=chain[j]-chain[j-1]
            if length>1.6*distance(points[ids[j-1]],points[i]):
                raise ValueError('Rail detour '+k)
            pair(keys[j-1],k,length,'rail')
    # Preserve intersections and zone crossings. Sum lengths over bend vertices.
    keep={i for i in connected if len(walk[i])!=2 or any(
        node(*points[i])['zone']!=node(*points[j])['zone'] for j in walk[i])}|set(entries)
    for i in sorted(keep):
        nodes[f'walk:{i}']=node(*points[i])
        for j,cost in walk[i].items():
            prev=i
            while j not in keep:
                nxt=next(n for n in walk[j] if n!=prev)
                cost+=walk[j][nxt]
                prev,j=j,nxt
            if j>i:
                pair(f'walk:{i}',f'walk:{j}',cost,'walk')
    zones=defaultdict(list)
    for k,v in nodes.items():
        zones[v['zone']].append(k)
    print(len(nodes),'nodes',len(edges),'directed edges',len(zones),'zones')
    return dict(synthetic=False,source='OpenStreetMap contributors (ODbL)',nodes=nodes,
                edges=edges,zones=zones,stop_order=keys,zone_size_m=250,station_ids=ids,
                track_metres_from_diva=chain,extract=meta)


if __name__=='__main__':
    graph=build_extract(Path(sys.argv[1]))
    Path('data/corridor-osm.json').write_text(json.dumps(graph,separators=(',',':')))
