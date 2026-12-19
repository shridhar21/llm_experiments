"""Process accounting and read-only Linux powercap measurements."""
from pathlib import Path
import time


def read_int(path):
    try:
        return int(path.read_text())
    except (OSError, ValueError):
        return None


def discover(root=Path('/sys/class/powercap')):
    zones = {}
    for path in sorted(root.glob('*rapl*:*')):
        # Some platforms expose the same hardware via MSR and MMIO.
        if 'mmio' in path.name:
            continue
        try:
            domain = (path / 'name').read_text().strip()
        except OSError:
            continue
        kind = 'package' if domain.startswith('package') else domain
        if kind in ('package', 'core', 'dram'):
            zones[path.name] = dict(kind=kind, domain=domain, path=str(path),
                                    range_uj=read_int(path / 'max_energy_range_uj'))
    return zones


def readings(zones):
    return {key: read_int(Path(z['path']) / 'energy_uj') for key, z in zones.items()}


def snapshot(proc, zones):
    memory = proc.memory_info()
    times = proc.cpu_times()
    return dict(rss=memory.rss, vms=memory.vms, user=times.user, system=times.system,
                t_ns=time.perf_counter_ns(), uj=readings(zones))


def account(zones, first, last, periodic):
    seconds = (last['t_ns'] - first['t_ns']) / 1e9
    user = (last['user'] - first['user']) * 1000
    system = (last['system'] - first['system']) * 1000
    result = dict(cpu_user_ms=user, cpu_system_ms=system, cpu_time_ms=user+system,
                  cpu_pct=(user+system)/(10*seconds), host_window_s=seconds,
                  rss_start_bytes=first['rss'], rss_end_bytes=last['rss'],
                  vms_start_bytes=first['vms'], vms_end_bytes=last['vms'])
    detail = {}
    for key, zone in zones.items():
        values = [first['uj'][key], *[sample.get(key) for sample in periodic], last['uj'][key]]
        total = wraps = 0
        limit = zone['range_uj']
        for a, b in zip(values, values[1:]):
            if a is None or b is None or min(a,b) < 0:
                total = None
                break
            if b < a:
                if not limit or a > limit or a < limit/2 or b > limit/2:
                    total = None
                    break
                wraps += 1
                total += limit
            total += b-a
        detail[key] = dict(energy_j=total/1e6 if total else None, wraps_assumed=wraps)
    for kind in ('package','core','dram'):
        values = [detail[k]['energy_j'] for k,z in zones.items() if z['kind']==kind]
        result[kind+'_j'] = sum(values) if values and None not in values else None
    result['package_w'] = result['package_j']/seconds if result['package_j'] else None
    result['host_raw'] = dict(first=first,last=last,zones=detail)
    return result
