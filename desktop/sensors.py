import meters
import json
import statistics
import threading
import time
import psutil
import host

now = time.perf_counter_ns


def changes(rows, field):
    previous = None
    times = []
    for row in rows:
        value = row[field]
        if value is not None and value != previous:
            times.append(row['counter_ns' if field=='energy_mj' else 't_ns'])
            previous = value
    return [(b-a)/1e6 for a,b in zip(times,times[1:])]


def describe(values):
    if not values:
        return dict(n=0)
    return dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values),
                minimum=min(values), maximum=max(values), sd=statistics.pstdev(values))


class Monitor:
    def __init__(self,folder,cfg,uuid):
        self.n=None
        self.meta=dict(power_api='unavailable',sample_ms=cfg['sample_ms'],errors={})
        if uuid:
            try:
                import pynvml as n
                n.nvmlInit()
                self.n=n
                self.h=n.nvmlDeviceGetHandleByUUID(str(uuid))
                self.meta.update(driver=str(n.nvmlSystemGetDriverVersion()),power_api='nvmlDeviceGetPowerUsage')
            except (ImportError,OSError,AttributeError,RuntimeError) as exc:
                self.meta['errors']['nvml']=str(exc)
            except Exception as exc:
                if type(exc).__module__!='pynvml':
                    raise
                self.meta['errors']['nvml']=str(exc)
        else:
            self.meta['errors']['nvml']='No NVIDIA device UUID selected'
        self.meter=meters.open_meter(self.meta)
        self.path=folder/'samples.jsonl'
        self.cfg=cfg
        self.proc=psutil.Process()
        self.stop=threading.Event()
        self.lock=threading.Lock()
        self.rows=[]
        self.job=None
        self.error=None
        self.zones=host.discover()
        self.counter_ms=None
        self.idle_w=None
        self.next_detail=0
        self.session=''
        self.meta['rapl']=self.zones
        if not self.zones:
            self.meta['errors']['rapl']='No accessible Linux powercap zones'

    def shutdown(self):
        if self.meter:
            self.meter.close()
        if self.n:
            self.n.nvmlShutdown()

    def platform_sample(self):
        return self.meter.read() if self.meter else {}

    def read(self,name,*args):
        if self.n is None or 'nvml' in self.meta['errors']:
            return None
        try:
            return getattr(self.n,'nvmlDeviceGet'+name)(self.h,*args)
        except (self.n.NVMLError,AttributeError) as exc:
            self.meta['errors'][name]=str(exc)
            return None

    def energy(self):
        return self.read('TotalEnergyConsumption')

    def point(self):
        start=now()
        power=self.read('PowerUsage')
        middle=now()
        energy=self.energy()
        end=now()
        return dict(t_ns=(start+middle)//2, power_mw=power, energy_mj=energy,
                    counter_ns=(middle+end)//2, query_ns=end-start,
                    request=self.job,session=self.session)

    def sample(self):
        with self.lock:
            row=self.point()
            if self.meter and isinstance(self.meter,meters.ApplePower):
                row['platform_meter']=self.platform_sample()
            if row['t_ns']>=self.next_detail:
                self.next_detail=row['t_ns']+self.cfg.get('detail_ms',200)*1_000_000
                u=self.read('UtilizationRates')
                m=self.read('MemoryInfo')
                mem=self.proc.memory_info()
                row.update(platform_meter=self.platform_sample(),gpu_pct=getattr(u,'gpu',None),memory_busy_pct=getattr(u,'memory',None),
                    used_bytes=getattr(m,'used',None),temp_c=self.read('Temperature',0),
                    sm_mhz=self.read('ClockInfo',1),memory_mhz=self.read('ClockInfo',2),
                    power_limit_mw=self.read('PowerManagementLimit'),throttle=self.read('CurrentClocksThrottleReasons'),
                    cpu_pct=self.proc.cpu_percent(),rss=mem.rss,vms=mem.vms,
                    ram_available=psutil.virtual_memory().available,rapl_uj=host.readings(self.zones))
            self.rows.append(row)
            return row

    def loop(self):
        try:
            while not self.stop.is_set():
                start=now()
                self.sample()
                delay=self.cfg['sample_ms']/1000-(now()-start)/1e9
                self.stop.wait(max(0.001,delay))
        except Exception as exc:
            self.error=exc

    def flush(self):
        with self.lock:
            rows,self.rows=self.rows,[]
        if self.error:
            raise RuntimeError('Telemetry worker failed') from self.error
        with self.path.open('a',encoding='utf8') as stream:
            for row in rows:
                stream.write(json.dumps(row)+'\n')
        return rows

    def start(self,session):
        self.session=session
        self.job='warmup'
        self.proc.cpu_percent()
        self.worker=threading.Thread(target=self.loop,daemon=True)
        self.worker.start()

    def calibrate(self):
        rows=self.flush()
        intervals=changes(rows,'energy_mj')
        self.counter_ms=max(intervals,default=None)
        self.meta.update(counter_change_ms=describe(intervals),
                         power_change_ms=describe(changes(rows,'power_mw')),
                         poll_ms=describe([(b['t_ns']-a['t_ns'])/1e6 for a,b in zip(rows,rows[1:])]),
                         query_us=describe([x['query_ns']/1000 for x in rows]))
        self.idle('idle_before')
        self.idle_w=self.meta['idle_before'].get('mean')

    def idle(self,name):
        with self.lock:
            self.job=name
            start=now()
        time.sleep(self.cfg['idle_seconds'])
        with self.lock:
            self.job=None
        rows=self.flush()
        self.meta[name]=describe([x['power_mw']/1000 for x in rows if x['t_ns']>=start and
                                  x['request']==name and x['power_mw'] is not None])

    def begin(self,key):
        self.platform_first=self.platform_sample()
        self.first=host.snapshot(self.proc,self.zones)
        with self.lock:
            self.job=key
            self.index=len(self.rows)
            self.before=self.point()

    def finish(self,start,end,first_token):
        with self.lock:
            after=self.point()
            self.job=None
            rows=self.rows[self.index:]
        last=host.snapshot(self.proc,self.zones)
        result=host.account(self.zones,self.first,last,[r['rapl_uj'] for r in rows if 'rapl_uj' in r])
        platform_last=self.platform_sample()
        result['host_raw'].update(platform_first=self.platform_first,platform_last=platform_last)
        platform_j=meters.summarize(self.platform_first,platform_last,[r['platform_meter'] for r in rows if 'platform_meter' in r])
        result['platform_energy_j']=json.dumps(platform_j)
        result['sensor_diagnostics']=json.dumps({k:self.meta[k] for k in
            ('errors','emi_errors','powermetrics_message','meter_error') if k in self.meta})
        readings=[self.before,*rows,after]
        points=[(r['t_ns'],r['power_mw']) for r in readings]
        result.update(self.window(readings,start,end))
        result.update(counter_start_ns=self.before['counter_ns'],counter_end_ns=after['counter_ns'])
        for name,left,right in [('through_first_token',start,first_token),('after_first_token',first_token,end)]:
            subset = [max((p for p in points if p[0]<=left),key=lambda p:p[0])]
            subset.extend(p for p in points if left<p[0]<right)
            subset.append(next(p for p in points if p[0]>=right))
            estimate=integrate_power(subset,left,right,self.cfg['sample_ms'])
            status=estimate['power_status']
            if right-left<1_000_000_000:
                status='under_1s'
            result[name+'_status']=status
            result[name+'_j']=estimate['integrated_gpu_j'] if status=='ok' else None
        return result

    def window(self,rows,start,end):
        points=[(r['t_ns'],r['power_mw']) for r in rows]
        result=integrate_power(points,start,end,self.cfg['sample_ms'])
        a,b=rows[0]['energy_mj'],rows[-1]['energy_mj']
        result.update(energy_fields(a,b,(end-start)/1e9,self.idle_w,self.cfg['carbon_g_per_kwh']))
        counts=[r['energy_mj'] for r in rows if r['energy_mj'] is not None]
        if a is None or b is None:
            status='unavailable'
        elif any(y<x for x,y in zip(counts,counts[1:])):
            status='decreased'
            result.update(gpu_j=None,net_gpu_j=None,gpu_co2_g=None)
        elif a==b:
            status='unchanged'
        elif self.counter_ms is None:
            status='unknown_cadence'
        elif (end-start)/1e6<2*self.counter_ms:
            status='short_window'
        else:
            status='ok'
        result.update(counter_status=status,power_under_1s=end-start<1_000_000_000,
                      counter_changes=len(changes(rows,'energy_mj')),power_changes=len(changes(rows,'power_mw')))
        return result

    def close(self):
        self.stop.set()
        self.worker.join()
        try:self.flush()
        finally:self.shutdown()


def integrate_power(points,start,end,sample_ms):
    """Integrate mW over ns, clipping linear segments to the request."""
    result=dict(integrated_gpu_j=None,power_status='off',power_samples=None,
                power_max_gap_ms=None,before_ns=None,before_mw=None,after_ns=None,after_mw=None)
    if not points:return result
    result.update(before_ns=points[0][0],before_mw=points[0][1],
                  after_ns=points[-1][0],after_mw=points[-1][1])
    inside=[(t,p) for t,p in points if start<t<end]
    result['power_samples']=len(inside)
    if not points[0][0]<=start<end<=points[-1][0]:
        return dict(result,power_status='incomplete_window')
    if len(inside)<2:return dict(result,power_status='too_few_samples')
    if any(p is None or p<0 for _,p in points):
        return dict(result,power_status='missing_power')
    gaps=[b-a for (a,_),(b,_) in zip(points,points[1:])]
    if min(gaps)<=0:return dict(result,power_status='invalid_timestamps')
    result['power_max_gap_ms']=max(gaps)/1e6
    if max(gaps)>3*sample_ms*1e6:return dict(result,power_status='sampling_gap')
    joules=0.0
    for (a,p),(b,q) in zip(points,points[1:]):
        left,right=max(start,a),min(end,b)
        if right<=left:continue
        slope=(q-p)/(b-a)
        pl=p+slope*(left-a)
        pr=p+slope*(right-a)
        joules+=(pl+pr)*0.5*(right-left)/1e12
    return dict(result,integrated_gpu_j=joules,power_status='ok')

def energy_fields(a,b,t,idle,ci):
    j=(b-a)/1000 if None not in (a,b) and b>a else None
    return dict(start_mj=a,end_mj=b,gpu_j=j,idle_w=idle,
        net_gpu_j=j-idle*t if j is not None and idle is not None else None,
        gpu_co2_g=j/3600000*ci if j is not None and ci is not None else None)


