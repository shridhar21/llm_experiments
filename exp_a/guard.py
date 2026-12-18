"""Read the one CUDA-visible device through the CUDA driver, before importing torch."""
import ctypes as c
import os,uuid

def validate(env):
    if not env.get('SLURM_JOB_ID') or env.get('SLURM_JOB_NUM_NODES',env.get('SLURM_NNODES'))!='1':
        raise RuntimeError('Expected a one-node Slurm job')
    visible=env.get('CUDA_VISIBLE_DEVICES','').strip()
    if not visible or ',' in visible or visible=='-1':
        raise RuntimeError('Expected one Slurm-visible GPU')
    if env.get('SLURM_GPUS_ON_NODE','1')!='1' or ',' in env.get('SLURM_JOB_GPUS',''):
        raise RuntimeError('Multiple GPUs allocated')
    if env.get('SLURM_NTASKS','1')!='1':
        raise RuntimeError('Expected one task')

def assigned_uuid():
    validate(os.environ)
    lib=c.CDLL('libcuda.so.1')
    def check(rc):
        if rc:raise RuntimeError(f'CUDA driver error {rc}')
    check(lib.cuInit(0))
    n=c.c_int()
    check(lib.cuDeviceGetCount(c.byref(n)))
    if n.value!=1:raise RuntimeError('CUDA driver must see exactly one GPU')
    device=c.c_int()
    check(lib.cuDeviceGet(c.byref(device),0))
    raw=(c.c_ubyte*16)()
    check(lib.cuDeviceGetUuid(c.byref(raw),device))
    return 'GPU-'+str(uuid.UUID(bytes=bytes(raw)))

if __name__=='__main__':print(assigned_uuid())
