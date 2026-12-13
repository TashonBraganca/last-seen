import json
import os
import tempfile
from io import BytesIO
from types import SimpleNamespace
import unittest
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest.mock import patch
from search.bridge import query, signature, validate, packet, frame_card
from search.service import Case, Handler


class Owner(BaseHTTPRequestHandler):
    def do_POST(self):
        q=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.packet=q
        rows=query(q,None,'integration-test','night_colour')
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({'candidates':rows}).encode())


class Wire:
    """Run real HTTP parsers on both sides without opening network sockets."""
    def __init__(self, server):
        self.server=server
        self.request=bytearray()
        self.output=bytearray()

    def settimeout(self, timeout):
        self.timeout=timeout

    def sendall(self, data):
        self.output.extend(data)

    def makefile(self, mode, *args):
        if args:
            return BytesIO(self.request)
        self.request,self.output=self.output,bytearray()
        self.server.handler(self,('127.0.0.1',1234),self.server)
        return BytesIO(self.output)

    def close(self):
        pass


def serve(test, handler):
    server=SimpleNamespace(handler=handler,server_port=8765)
    def connect(conn):
        conn.sock=Wire(server)
    patcher=patch.object(HTTPConnection,'connect',connect)
    patcher.start()
    test.addCleanup(patcher.stop)
    return server


class Integration(unittest.TestCase):
    def test_protocol(self):
        card=frame_card('contracts/frame_demo.json')
        cam=dict(cam_id='C000',clock_trust='unknown')
        q=packet(card,'test',cam,1380,'infrared',40,'key','auth')
        self.assertFalse(q['cues'])
        self.assertEqual(q['windows'][0]['end_cam_clock'],1420)
        row=query(q,None,'key','infrared')[0]
        for changes in [dict(case_id='another'),dict(t_cam_clock=0),dict(lr=float('nan')),
                        dict(thumb_path='../file.jpg'),dict(cam_id='C002')]:
            with self.assertRaises(ValueError):
                validate([dict(row,**changes)],q)
        q['top_k']=10
        with self.assertRaises(ValueError):
            query(q,None,'key','infrared')

    def test_external_owner(self):
        server=serve(self,Owner)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,LAST_SEEN_KEY='integration-test'):
            p=Path(tmp)/'frame.json'
            p.write_text(json.dumps(dict(frame_card('contracts/frame_demo.json'),placeholder=False)))
            case=Case(frame=p,owner_port=server.server_port)
            self.addCleanup(case.log.db.close)
            s=case.state()
            i=next(i for i,a in enumerate(s['actions']) if a['kind']=='owner_query')
            new=case.command(dict(op='approve',index=i,revision=s['revision']))
            q=server.packet
            self.assertEqual(signature(q,'integration-test'),q['hmac'])
            self.assertEqual(new['events'][-1]['kind'],'candidate')
            self.assertEqual(s['probabilities'],new['probabilities'])
            self.assertNotIn('embedding',json.dumps(new))

    def test_console(self):
        server=serve(self,Handler)
        with tempfile.TemporaryDirectory() as tmp:
            db=Path(tmp)/'case.db'
            server.case=Case(db)
            server.case.state()
            def request(path,data=None,status=200):
                conn=HTTPConnection('127.0.0.1',server.server_port,timeout=15)
                try:
                    conn.request('POST' if data else 'GET',path,json.dumps(data) if data else None,
                                 {'Content-Type':'application/json'})
                    res=conn.getresponse()
                    raw=res.read()
                    self.assertEqual(res.status,status,raw[:200])
                    return json.loads(raw) if res.getheader('Content-Type')=='application/json' else raw
                finally:
                    conn.close()
            try:
                for url in ['/','/map','/map.js','/console.js','/style.css','/replay']:
                    self.assertTrue(request(url))
                s=request('/state')
                prior=s['probabilities']
                def do(op,**kwargs):
                    nonlocal s
                    s=request('/command',dict(op=op,revision=s['revision'],**kwargs))
                def approve(kind):
                    do('approve',index=next(i for i,a in enumerate(s['actions']) if a['kind']==kind))
                approve('owner_query')
                do('confirm',id=s['events'][-1]['id'])
                event=s['events'][-1]['id']
                if s['placeholder']:
                    self.assertNotEqual(prior,s['probabilities'])
                approve('field_check')
                approve('preserve')
                do('reject',id=event)
                self.assertEqual(prior,s['probabilities'])
                self.assertEqual(s['tasks'][-2]['state'],'WITHDRAWAL_PENDING')
                self.assertEqual(s['tasks'][-1]['state'],'APPROVED')
                do('ack',id=s['tasks'][-2]['id'])
                do('review_negative',cam='C000')
                do('clock_ref',cam='C000',offset=40)
                do('camera_offline',cam='C000')
                do('advance')
                self.assertFalse(any(a['target']=='C000' for a in s['actions']))
                request('/command',dict(op='advance',revision=[0,0]),400)
            finally:
                server.case.log.db.close()
            restored=Case(db)
            try:
                self.assertEqual(restored.state()['revision'],s['revision'])
            finally:
                restored.log.db.close()
