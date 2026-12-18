import unittest
from guard import validate

class Guard(unittest.TestCase):
    def test_allocation(self):
        e=dict(SLURM_JOB_ID='87',SLURM_JOB_NUM_NODES='1',CUDA_VISIBLE_DEVICES='3')
        validate(e)
        for k,v in [('SLURM_JOB_ID',''),('SLURM_JOB_NUM_NODES','2'),('CUDA_VISIBLE_DEVICES',''),('CUDA_VISIBLE_DEVICES','0,1'),('SLURM_GPUS_ON_NODE','2'),('SLURM_NTASKS','2')]:
            with self.assertRaises(RuntimeError):validate({**e,k:v})

if __name__=='__main__':unittest.main()
