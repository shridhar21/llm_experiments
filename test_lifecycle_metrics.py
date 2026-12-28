import unittest
from lifecycle_metrics import occupancy
class Test(unittest.TestCase):
    def test_constant(self):
        rows=[{'t_ns':0,'m':2**30},{'t_ns':2000000000,'m':2**30}]
        v=occupancy(rows,0,2000000000,'m',3000000000)
        self.assertEqual(v['gib_s_observed'],2)
        self.assertEqual(v['coverage'],1)
    def test_clip(self):
        rows=[{'t_ns':0,'m':2**30},{'t_ns':4000000000,'m':2**30}]
        self.assertEqual(occupancy(rows,1000000000,3000000000,'m',5000000000)['gib_s_observed'],2)
    def test_gap(self):
        rows=[{'t_ns':0,'m':2**30},{'t_ns':4000000000,'m':2**30}]
        self.assertEqual(occupancy(rows,0,4000000000,'m',1000000000)['coverage'],0)
if __name__=='__main__':unittest.main()
