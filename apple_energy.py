"""Apple powermetrics interval collector; no NVIDIA counters are fabricated."""
import collections
import json
import os
import re
import subprocess
import threading
import time

now = time.perf_counter_ns
HEADER = re.compile(r'^\*\*\* Sampled system activity .*\(([\d.]+)ms elapsed\)')
POWER = re.compile(r'^(CPU|GPU|ANE|Combined) Power(?:\s*\([^)]*\))?:\s*([\d.]+)\s*mW\s*$')

class ApplePower:
    def __init__(self, meta):
        self.meta = meta
        self.interval_ms = int(meta.get('apple_sample_ms', 500))
        if self.interval_ms < 100:
            raise ValueError('apple_sample_ms must be >= 100; recommended initial value: 500')
        self.cv = threading.Condition()
        self.history = collections.deque(maxlen=200000)
        self.latest = {}
        self.ready = threading.Event()
        self.stopping = False
        self.stderr = collections.deque(maxlen=20)
        self.pending = None
        self.command = ([] if os.geteuid() == 0 else ['sudo', '-n']) + [
            '/usr/bin/powermetrics', '--samplers', 'cpu_power,gpu_power',
            '-i', str(self.interval_ms), '-n', '-1', '-b', '1']
        self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1)
        self.err_thread = threading.Thread(target=self._errors, daemon=True)
        self.thread = threading.Thread(target=self.collect, daemon=True)
        self.err_thread.start()
        self.thread.start()
        if not self.ready.wait(max(10, 5*self.interval_ms/1000)):
            self.close()
            meta['meter_error'] = 'No complete CPU/GPU sample: ' + '\n'.join(self.stderr)
        meta.update(apple_command=self.command, apple_sample_ms=self.interval_ms,
                    apple_energy_scope='estimated system CPU/GPU/ANE rails; not process-exclusive or wall energy',
                    apple_time_basis='sample header receive time minus reported elapsed; pipe delay uncorrected')
        if self.latest:
            meta['platform_power_api'] = 'powermetrics'

    def _errors(self):
        for line in self.process.stderr:
            self.stderr.append(line.rstrip())
            self.meta['powermetrics_message'] = line.rstrip()[-500:]

    def feed(self, line, stamp=None):
        stamp = now() if stamp is None else stamp
        h = HEADER.search(line)
        if h:
            self._publish()
            duration = int(float(h[1])*1e6)
            self.pending = dict(start_ns=stamp-duration, end_ns=stamp,
                                elapsed_ns=duration, power_mw={})
            return
        p = POWER.match(line.strip())
        if not p or self.pending is None:
            return
        domain, value = p[1], float(p[2])
        # Prefer the processor block GPU value. A second GPU block can differ.
        self.pending['power_mw'].setdefault(domain, value)
        if domain == 'Combined':
            self._publish()

    def _publish(self):
        frame, self.pending = self.pending, None
        if not frame or not {'CPU','GPU'} <= frame['power_mw'].keys():
            return
        with self.cv:
            self.history.append(frame)
            self.latest = {k:dict(mw=v, received_ns=frame['end_ns'],
                start_ns=frame['start_ns'], end_ns=frame['end_ns'])
                for k,v in frame['power_mw'].items()}
            self.cv.notify_all()
        self.ready.set()

    def collect(self):
        try:
            for line in self.process.stdout:
                self.feed(line)
            self._publish()
        except Exception as exc:
            self.meta['meter_error'] = repr(exc)
        finally:
            self.meta['powermetrics_exit'] = self.process.wait()
            with self.cv:
                self.cv.notify_all()

    def read(self):
        with self.cv:
            return {k:dict(v) for k,v in self.latest.items()}

    def integrate(self, start, end, wait=True):
        if wait:
            deadline = time.monotonic() + max(3, 4*self.interval_ms/1000)
            with self.cv:
                while (not self.history or self.history[-1]['end_ns'] < end):
                    left = deadline-time.monotonic()
                    if left <= 0 or self.process.poll() is not None:
                        break
                    self.cv.wait(left)
        with self.cv:
            frames = list(self.history)
        duration = end-start
        result = dict(status='unavailable', duration_s=duration/1e9,
                      method='interval-average power times clipped interval duration',
                      boundary_allocation='uniform power within each reported interval',
                      time_alignment='host receive timestamp; pipe latency not calibrated',
                      sample_interval_ms=self.interval_ms, domains={})
        if duration <= 0:
            return dict(result, status='invalid_window')
        for domain in ('CPU','GPU','ANE','Combined'):
            covered=0
            joules=0.0
            count=0
            cursor=start
            max_gap=0
            longest=0
            for frame in frames:
                if domain not in frame['power_mw']:
                    continue
                left=max(start, frame['start_ns'], cursor)
                right=min(end, frame['end_ns'])
                if right <= left:
                    continue
                max_gap=max(max_gap, left-cursor)
                covered += right-left
                joules += frame['power_mw'][domain]*(right-left)/1e12
                cursor=right
                count+=1
                longest=max(longest, frame['elapsed_ns'])
            max_gap=max(max_gap, end-cursor)
            coverage=covered/duration
            # Allow only tiny receive-timestamp jitter gaps; no unbounded extrapolation.
            tolerance=max(2_000_000, int(.02*duration))
            status=('ok' if coverage >= .98 and max_gap <= tolerance else 'partial') if count else 'unavailable'
            result['domains'][domain]=dict(j=joules if status=='ok' else None,
                observed_j=joules if count else None, coverage=coverage,
                samples=count, max_gap_ms=max_gap/1e6,
                largest_interval_ms=longest/1e6,
                subinterval_window=bool(longest and duration < longest), status=status)
        result['status']=result['domains']['GPU']['status']
        return result

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.thread.join(timeout=3)
        self.err_thread.join(timeout=3)


def install_monitor(original, meters):
    class AppleAwareMonitor(original):
        def __init__(self, folder, cfg, uuid):
            # Keep original initialization/NVML/Windows/Linux behavior intact.
            super().__init__(folder, cfg, uuid)
            self.apple_idle = {}
            if isinstance(self.meter, ApplePower):
                self.meta['nvml_power_api'] = self.meta['power_api']
                self.meta['power_api'] = 'powermetrics (separate apple_* fields)'

        def idle(self, name):
            start=now()
            super().idle(name)
            end=now()
            if isinstance(self.meter, ApplePower):
                measurement=self.meter.integrate(start,end)
                self.meta[name+'_apple']=measurement
                if name == 'idle_before':
                    self.apple_idle={k:v['j']/measurement['duration_s']
                        for k,v in measurement['domains'].items() if v['j'] is not None}
                    self.meta['apple_idle_w']=self.apple_idle

        def window(self, rows, start, end):
            result=super().window(rows,start,end)
            if isinstance(self.meter, ApplePower):
                measurement=self.meter.integrate(start,end)
                result['apple_energy_json']=json.dumps(measurement)
                result['apple_energy_status']=measurement['status']
                duration=(end-start)/1e9
                ci=self.cfg.get('carbon_g_per_kwh')
                for domain, value in measurement['domains'].items():
                    prefix='apple_'+domain.lower()
                    j=value['j']
                    idle=self.apple_idle.get(domain)
                    result[prefix+'_j']=j
                    result[prefix+'_coverage']=value['coverage']
                    result[prefix+'_net_j']=j-idle*duration if j is not None and idle is not None else None
                    result[prefix+'_co2_g']=j/3600000*ci if j is not None and ci is not None else None
                result['apple_energy_scope']='system rail estimates, not process-exclusive or wall energy'
            return result

        def finish(self, start, end, first_token):
            result=super().finish(start,end,first_token)
            if isinstance(self.meter, ApplePower):
                # Preserve old observed-interval fields, but expose audited request-clipped energy.
                for label,a,b in [('through_first_token',start,first_token),('after_first_token',first_token,end)]:
                    result['apple_'+label+'_json']=json.dumps(self.meter.integrate(a,b))
            return result
    return AppleAwareMonitor
