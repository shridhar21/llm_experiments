import collections
import threading
import unittest
from apple_energy import ApplePower

class Tests(unittest.TestCase):
    def meter(self):
        obj=ApplePower.__new__(ApplePower)
        obj.cv=threading.Condition()
        obj.history=collections.deque()
        obj.latest={}
        obj.ready=threading.Event()
        obj.pending=None
        obj.interval_ms=500
        return obj

    def test_parser_duplicate_gpu(self):
        m=self.meter()
        m.feed('*** Sampled system activity (test) (500.00ms elapsed) ***',1_000_000_000)
        for line in ['CPU Power: 404 mW','GPU Power: 81 mW','ANE Power: 0 mW',
                     'Combined Power (CPU + GPU + ANE): 485 mW','GPU Power: 83 mW']:
            m.feed(line)
        self.assertEqual(len(m.history),1)
        self.assertEqual(m.latest['GPU']['mw'],81)
        self.assertEqual(m.latest['Combined']['mw'],485)

    def test_clipped_intervals(self):
        m=self.meter()
        m.history.extend([dict(start_ns=0,end_ns=500_000_000,elapsed_ns=500_000_000,power_mw={'GPU':1000,'CPU':2000}),
                          dict(start_ns=500_000_000,end_ns=1_000_000_000,elapsed_ns=500_000_000,power_mw={'GPU':3000,'CPU':2000})])
        x=m.integrate(250_000_000,750_000_000,wait=False)
        self.assertAlmostEqual(x['domains']['GPU']['j'],1.0)
        self.assertAlmostEqual(x['domains']['CPU']['j'],1.0)
        self.assertIsNone(x['domains']['ANE']['j'])

    def test_missing_coverage_not_zero(self):
        m=self.meter()
        x=m.integrate(0,1_000_000_000,wait=False)
        self.assertIsNone(x['domains']['GPU']['j'])
        self.assertEqual(x['status'],'unavailable')

    def test_partial_not_accepted(self):
        m=self.meter()
        m.history.append(dict(start_ns=0,end_ns=500_000_000,elapsed_ns=500_000_000,power_mw={'GPU':1000}))
        x=m.integrate(0,1_000_000_000,wait=False)
        self.assertIsNone(x['domains']['GPU']['j'])
        self.assertEqual(x['domains']['GPU']['coverage'],.5)

if __name__=='__main__': unittest.main()
