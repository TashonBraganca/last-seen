import unittest
from search.registry import grid,registry
from search.planner import Tables
from search.city_clock import city_state,departure
from search.replay import replay
from search.evidence_log import Log


class Pipeline(unittest.TestCase):
    def test_clock(self):
        c=dict(online=True,night_mode='infrared',lit_street=False,access_hours=[9,22])
        self.assertEqual(city_state(900,c)['light'],'day')
        self.assertEqual(city_state(1380,c)['light'],'infrared')
        self.assertFalse(city_state(1380,c)['reachable'])
        self.assertEqual(departure(120),240)

    def test_replay(self):
        g=grid()
        cams=registry(g)
        tables=Tables()
        cams[0].update(online=True,clock_trust='synced')
        log=Log()
        def run():
            return replay(log,g,cams,tables,900,30)
        prior=run()
        self.assertAlmostEqual(sum(prior['probabilities'].values()),1)
        self.assertTrue(all(a['state']=='PROPOSED' for a in prior['actions']))
        log.record('review_negative','C000',dict(start_cam_clock=910,end_cam_clock=930))
        self.assertNotEqual(prior['probabilities'],run()['probabilities'])
        log.record('clock_ref','C000',dict(offset_min=40))
        self.assertEqual(prior['probabilities'],run()['probabilities'])
        log.record('camera_offline','C000')
        self.assertFalse(any(a['target']=='C000' for a in run()['actions']))
        log.db.close()
