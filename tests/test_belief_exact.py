import unittest
import numpy as np
from search.trajectories import posterior, coverage
from search.evidence_log import Log


class Exact(unittest.TestCase):
    def test_three_camera(self):
        # Four routes pass AB, AC, B and C respectively.
        truth=np.array([.2*.5*.8,.3*.5*.6,.1*.8,.4*.6])
        ids=np.random.default_rng(321).choice(4,5000,p=[.2,.3,.1,.4])
        factors=[1-p*np.isin(ids,r) for p,r in [(.5,[0,1]),(.2,[0,2]),(.4,[1,3])]]
        w=posterior(factors,len(ids))
        np.testing.assert_allclose(np.bincount(ids,weights=w),truth/truth.sum(),atol=.02)

    def test_clock(self):
        self.assertEqual(coverage(100,[(139,141)],40),1)
        self.assertEqual(coverage(100,[(139,141)],0),0)
        self.assertEqual(coverage(100,[(95,105)]),coverage(100,[(95,103),(99,105)]))

    def test_retraction(self):
        log=Log()
        a=log.record('frame')
        b=log.record('confirm')
        t=log.propose('field_check','Diva',[[a,b]])
        log.propose('preserve','Kalyan',[[a],[b]])
        log.transition(t,'APPROVED')
        log.record('reject',supersedes=b)
        self.assertEqual([r['state'] for r in log.latest()],['WITHDRAWAL_PENDING','PROPOSED'])
        log.transition(t,'ACK')
        self.assertEqual(log.replay(list,lambda x,e:x+[e['kind']],list),['frame','reject'])
        log.db.close()
