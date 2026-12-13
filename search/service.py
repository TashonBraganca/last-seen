"""Local, single-operator search console. Run with python -m search.service."""
import argparse
import hashlib
import json
import os
import secrets
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import unquote

from .bridge import frame_card, packet, query, require
from .city_clock import city_state
from .evidence_log import Log
from .planner import Tables
from .registry import load
from .replay import replay
from .trajectories import Routes


class Case:
    def __init__(self, db=':memory:', frame='contracts/frame_demo.json', start=1350,
                 owner_port=None, case='demo', auth='simulation'):
        self.card = frame_card(frame)
        self.owner_port, self.case, self.auth = owner_port, case, auth
        self.secret = os.getenv('LAST_SEEN_KEY') or ('' if owner_port else secrets.token_hex())
        require(self.secret and (not owner_port or not self.card.get('placeholder',True)),
                'Owner mode needs LAST_SEEN_KEY and a non-placeholder frame')
        self.start = start
        self.graph = load()
        self.cams = json.loads(Path('data/cameras.json').read_text())
        self.by_id = {c['cam_id']:c for c in self.cams}
        self.tables = Tables()
        self.log = Log(db)
        meta = dict(lookalike_share=self.card.get("lookalike_share",0),case=case, start=start, owner_port=owner_port,
                    capture_hour_bins=self.card['capture_hour_bins'],
                    fingerprint=hashlib.sha256(json.dumps([self.card,self.tables.versions,self.cams],
                                                         sort_keys=True).encode()).hexdigest())
        if not self.log.active():
            self.log.record('frame',payload=meta)
        require(self.log.active()[0]['payload']==meta, 'Changed inputs. Use a new --db file.')
        self.bank = Routes(self.graph,start,horizon=450,bins=meta['capture_hour_bins'])

    def state(self):
        events = self.log.active()
        elapsed = next((e['payload']['minutes'] for e in reversed(events) if e['kind']=='advance'),30)
        self.now = self.start + elapsed
        s = replay(self.log,self.graph,self.cams,self.tables,self.start,elapsed,bank=self.bank)
        blocked = {e['cam_id'] for e in events if e['kind'] in ('camera_offline','owner_refused')}
        states = []
        for c in self.cams:
            st = city_state(self.now,c)
            states.append('offline' if not c['online'] or c['cam_id'] in blocked else
                          'closed' if not st['reachable'] else st['light'])
        s.update(now=self.now,elapsed=elapsed,states=states,events=events,tasks=self.log.latest(),
                 simulated=not self.owner_port,case=self.case,
                 frame={k:v for k,v in self.card.items() if k!='embedding'})
        s['revision'] = [events[-1]['id'],sum(t['version'] for t in s['tasks'])]
        self.current = s
        return s

    def command(self, data):
        s = self.current
        require(data['revision']==s['revision'], 'Stale view. Refresh the page.')
        op = data['op']
        events = s['events']
        cid = data.get('cam')
        if op=='advance':
            require(s['elapsed']<360,'End of search window')
            self.log.record(op,payload={'minutes':s['elapsed']+10})
        elif op in ('confirm','reject'):
            e = next((e for e in events if e['id']==data['id']),None)
            require(e and (e['kind']=='candidate' or op=='reject' and e['kind']=='confirm'),
                    'Select an active candidate')
            self.log.record(op,e['cam_id'],e['payload'],e['id'])
        elif op in ('camera_offline','owner_refused','review_negative','clock_ref'):
            require(cid in self.by_id, 'Unknown camera')
            prev = None
            payload = {}
            offset = next((e for e in reversed(events) if e['kind']=='clock_ref' and e['cam_id']==cid),None)
            if op=='review_negative':
                require(self.by_id[cid]['online'] and not any(e['cam_id']==cid and
                        e['kind'] in ('camera_offline','owner_refused') for e in events),'Camera unavailable')
                delta = offset['payload']['offset_min'] if offset else 0
                a=data.get('start_cam_clock',self.now-30+delta)
                b=data.get('end_cam_clock',self.now+delta)
                require(type(a) is int and type(b) is int and self.start+delta<=a<=b<=self.now+delta,
                        'Enter recorder minutes within the elapsed search')
                payload = dict(start_cam_clock=a,end_cam_clock=b)
            if op=='clock_ref':
                value=data['offset']
                require(type(value) is int and abs(value)<=720,'Invalid offset')
                payload={'offset_min':value}
                prev=offset and offset['id']
            self.log.record(op,cid,payload,prev)
        elif op in ('ack','done'):
            require(any(t['id']==data['id'] for t in s['tasks']),'Unknown task')
            self.log.transition(data['id'],op.upper())
        elif op=='approve':
            i=data['index']
            require(type(i) is int and 0<=i<len(s['actions']),'Unknown action')
            a=s['actions'][i]
            cid=a['target']
            require(not any(t['kind']==a['kind'] and t['target']['target']==cid and
                    t['state'] in ('APPROVED','WITHDRAWAL_PENDING') for t in s['tasks']), 'Already assigned')
            rows=[]
            if a['kind']=='owner_query':
                cam=self.by_id[cid]
                light=city_state(self.now,cam)['light']
                delta=next((e['payload']['offset_min'] for e in reversed(events)
                            if e['cam_id']==cid and e['kind']=='clock_ref'),None)
                q=packet(self.card,self.case,cam,self.now,light,delta,self.secret,self.auth)
                rows=query(q,self.owner_port,self.secret,light)
            support=[events[0]['id']]
            if a['kind']!='preserve':
                related={e['cam_id'] for e in events if e['kind'] in ('confirm','review_negative')
                         and self.by_id[e['cam_id']]['zone']==a['zone']}
                support.extend(e['id'] for e in events if e['cam_id'] in related
                               and e['kind'] in ('confirm','clock_ref','review_negative'))
            key=self.log.propose(a['kind'],dict(target=cid,zone=a['zone'],approved_at=self.now),[support])
            self.log.transition(key,'APPROVED')
            if a['kind']=='owner_query':
                self.log.record('owner_reply',cid,dict(count=len(rows),windows=q['windows']))
                def identity(row):
                    return tuple(row.get(k) for k in ('t_cam_clock','height_px','score','thumb_path'))
                known={identity(e['payload']) for e in events if e['cam_id']==cid
                       and e['kind'] in ('candidate','confirm','reject')}
                for row in rows:
                    if identity(row) not in known:
                        known.add(identity(row))
                        self.log.record('candidate',cid,dict(row,simulated=not self.owner_port))
                self.log.transition(key,'DONE')
        else:
            raise ValueError('Unknown command')
        return self.state()


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def send(self, body, mime='application/json', status=200):
        if not isinstance(body,bytes):
            body=json.dumps(body,allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        self.wfile.write(body)

    def valid(self):
        host=self.headers.get('Host')
        if host not in (f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'):
            return False
        return self.headers.get('Origin','http://'+host)=='http://'+host

    def do_GET(self):
        if not self.valid():
            return self.send({},status=403)
        if self.path=='/map':
            case=self.server.case
            from demo.export import map_data
            return self.send(map_data(case.graph,case.cams))
        if self.path=='/state':
            return self.send(self.server.case.state())
        if self.path.startswith('/thumb/'):
            name=unquote(self.path[7:])
            root=Path('thumbs').resolve()
            p=(root/name).resolve()
            if p.parent==root and p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png'):
                return self.send(p.read_bytes(),'image/png' if p.suffix.lower()=='.png' else 'image/jpeg')
        files={'/':('console.html','text/html; charset=utf-8'),'/console.js':('console.js','text/javascript'),
               '/replay':('index.html','text/html; charset=utf-8'),
               '/style.css':('style.css','text/css'),'/map.js':('map.js','text/javascript')}
        if self.path not in files:
            return self.send({},status=404)
        path,mime=files[self.path]
        self.send((Path('demo')/path).read_bytes(),mime)

    def do_POST(self):
        if not self.valid() or self.path!='/command' or self.headers.get_content_type()!='application/json':
            return self.send({},status=403)
        try:
            length=int(self.headers.get('Content-Length','0'))
            require(0<length<8192,'Invalid request size')
            data=json.loads(self.rfile.read(length))
            require(isinstance(data,dict),'Expected an object')
            self.send(self.server.case.command(data))
        except (ValueError,KeyError,TypeError,OSError,OverflowError) as exc:
            self.send({'error':str(exc)},status=400)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8766)
    parser.add_argument('--db',default='data/review-demo.sqlite')
    parser.add_argument('--frame',default='contracts/frame_demo.json')
    parser.add_argument('--start',type=int,default=1350)
    parser.add_argument('--owner-port',type=int)
    parser.add_argument('--case',default='demo')
    parser.add_argument('--auth',default='simulation')
    opts=vars(parser.parse_args())
    with HTTPServer(('127.0.0.1',opts.pop('port')),Handler) as server:
        server.case=Case(**opts)
        server.case.state()
        print(f'http://127.0.0.1:{server.server_port}',flush=True)
        server.serve_forever()
