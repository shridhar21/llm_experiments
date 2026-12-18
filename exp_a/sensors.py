import time,threading,json,psutil,statistics
from pathlib import Path
now=time.perf_counter_ns

class Monitor:
    def __init__(self,folder,cfg,uuid):
        import pynvml as n
        n.nvmlInit()
        self.n=n
        self.h=n.nvmlDeviceGetHandleByUUID(str(uuid))
        self.path=folder/'samples.jsonl'
        self.cfg=cfg
        self.proc=psutil.Process()
        self.stop=threading.Event()
        self.idle=[]
        self.job=None
        self.rapl=[]
    def read(self,name,*args):
        try:return getattr(self.n,'nvmlDeviceGet'+name)(self.h,*args)
        except (self.n.NVMLError,AttributeError):return None
    def energy(self):return self.read('TotalEnergyConsumption')
    def sample(self):
        u=self.read('UtilizationRates')
        m=self.read('MemoryInfo')
        rapl={}
        for p in self.rapl:
            try:rapl[p.parent.name]=int(p.read_text())
            except OSError:pass
        return dict(t_ns=now(),request=self.job,power_mw=self.read('PowerUsage'),energy_mj=self.energy(),
            gpu_pct=getattr(u,'gpu',None),memory_busy_pct=getattr(u,'memory',None),
            used_bytes=getattr(m,'used',None),temp_c=self.read('Temperature',0),
            sm_mhz=self.read('ClockInfo',1),memory_mhz=self.read('ClockInfo',2),
            power_limit_mw=self.read('PowerManagementLimit'),throttle=self.read('CurrentClocksThrottleReasons'),
            cpu_pct=self.proc.cpu_percent(),rss=self.proc.memory_info().rss,ram_available=None,
            rapl_uj=rapl)
    def loop(self):
        with self.path.open('a',buffering=1) as f:
            while not self.stop.is_set():
                x=self.sample()
                if self.job=='idle' and x['power_mw'] is not None:self.idle.append(x['power_mw'])
                print(json.dumps(x),file=f)
                self.stop.wait(self.cfg['sample_ms']/1000)
    def start(self):
        self.job='idle'
        self.worker=threading.Thread(target=self.loop,daemon=True)
        self.worker.start()
        time.sleep(self.cfg['idle_seconds'])
        self.job=None
        self.idle_w=statistics.mean(self.idle)/1000 if self.idle else None
    def close(self):
        self.stop.set()
        self.worker.join()
        self.n.nvmlShutdown()

def energy_fields(a,b,t,idle,ci):
    j=(b-a)/1000 if None not in (a,b) and b>a else None
    return dict(start_mj=a,end_mj=b,gpu_j=j,idle_w=idle,
        net_gpu_j=j-idle*t if j is not None and idle is not None else None,
        gpu_co2_g=j/3600000*ci if j is not None and ci is not None else None)
