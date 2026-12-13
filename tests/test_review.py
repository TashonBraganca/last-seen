import json
import tempfile
import unittest
import warnings
from pathlib import Path
import numpy as np
from eval.run_sweep import wrong_drop, cell
from search.bridge import frame_card
from search.city_clock import city_state
from search.planner import Tables, plan
from search.registry import grid, registry
from search.trajectories import Routes, posterior


class Review(unittest.TestCase):
    def test_stay_and_boundary(self):
        bank=Routes(grid(),100,3,12)
        bank.path[:]=0
        bank.path[1,[3,5,7]]=1
        bank.path[2,3:9]=1
        camera=dict(zone=bank.zones[0],online=True,clock_trust='synced')
        actual=bank.review(camera,[(102,107),(105,111)],lambda t:.5)
        np.testing.assert_allclose(actual,[.5,.5,.25])

    def test_capture_wrap_and_clock(self):
        b=Routes(grid(),1450,100,60,bins=[[0,.5,1]])
        self.assertTrue(all(1440<=t<=1470 for t in b.capture))
        b.path[:]=0
        self.assertTrue((b.candidate(b.zones[0],100,3,True)>b.candidate(b.zones[0],100,3)).all())

    def test_registry(self):
        g=grid()
        cams=registry(g)
        for c in cams[:len(g['stop_order'])]:
            self.assertTrue(c['networked'] and c['online'])
            self.assertEqual(city_state(1380,c)['light'],'night_colour')
        for c in cams:
            self.assertEqual(c['networked'],c['owner_type'] not in ('shop','housing'))
        self.assertTrue(np.histogram([1.1*c['px_per_m'] for c in cams],[0,32,48,64,96,128,10000])[0].min()>0)

    def test_deadline_and_outside(self):
        g=grid()
        b=Routes(g,900,100,150)
        b.path[:]=b.index['outside']
        b.path[0]=b.stations[0]
        w=posterior([],100)
        cams=registry(g)
        tables=Tables()
        def remaining(minute):
            return next(a['deadline'] for a in plan(b,w,cams,tables,minute)
                        if a['kind']=='preserve' and a['target']=='C000')
        self.assertEqual(remaining(30)-remaining(90),60)

    def test_embedding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'frame.json'
            card=frame_card('contracts/frame_demo.json')
            for size in (768,1280,2048):
                path.write_text(json.dumps(dict(card,embedding=[1]*size)))
                self.assertEqual(len(frame_card(path)['embedding']),size)
            path.write_text(json.dumps(dict(card,embedding=[0]*512)))
            with self.assertRaises(ValueError):
                frame_card(path)

    def test_schema_and_caps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('pod_table','lr_table','conformal'):
                src=Path('contracts')/(name+'.json')
                data=json.loads(src.read_text())
                if name=='pod_table':
                    data['height_bins_px']=list(map(float,data['height_bins_px']))
                    for k in ('p_detect','p_recognise'):
                        data[k].pop('dusk',None)
                    data['p_detect']['day'][0]=None
                if name=='lr_table':
                    data['lr'].pop('dusk',None)
                    for table in data['lr'].values():
                        table['0-32']=table.pop('0')
                        table['0-32']=[10]*(len(data['score_bins'])-1)
                if name=='conformal':
                    data['mean_list_size'].pop('dusk',None)
                (root/src.name).write_text(json.dumps(data))
            with warnings.catch_warnings(record=True):
                tables=Tables(root)
            self.assertEqual(tables.likelihood('day',20,.5,.5),2)
            self.assertEqual(tables.pod_table['p_detect']['day'][0],0)
            self.assertIn('dusk',tables.lr_table['lr'])

    def test_no_negative_control(self):
        self.assertFalse(wrong_drop(.005,.005))
        self.assertFalse(wrong_drop(.01,.01-1e-15))
        self.assertTrue(wrong_drop(.02,.005))
        g=grid()
        banks=Routes(g,1350,80,390),Routes(g,1350,10,390,seed=82)
        cams=registry(g,30)
        for c in cams:
            c['online']=False
        stats=cell(g,cams,Tables(),1380,1,10,52,1,banks)
        for m in stats['metrics'].values():
            self.assertEqual(m['wrong'],0)
            self.assertEqual(m['false_per_hour'],0)
            self.assertTrue(m['contact_min'] is None or m['contact_min']>=10)
