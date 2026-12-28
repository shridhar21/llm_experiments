import unittest
from memory_telemetry import summarize,FIELDS
class Tests(unittest.TestCase):
    def row(self,t,v):
        return dict(t_ns=t,errors={},**{k:v for k in FIELDS})
    def test_clipping(self):
        s=summarize([self.row(0,100),self.row(20,2),self.row(40,8),self.row(80,100)],10,60)
        self.assertEqual(s['sample_count'],2)
        self.assertEqual(s['rss_bytes']['max'],8)
        self.assertEqual(s['system_available_bytes']['min'],2)
    def test_missing(self):
        s=summarize([],0,1000000000)
        self.assertIsNone(s['mps_tensor_bytes']['max'])
        self.assertEqual(s['sample_count'],0)
        self.assertEqual(s['max_gap_ms'],1000)
if __name__=='__main__': unittest.main()
