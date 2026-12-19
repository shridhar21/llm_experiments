"""Optional read-only platform meters. Windows structures follow the SDK emi.h."""
import ctypes as c
import platform
import re
import struct
import subprocess
import threading
import time
import uuid


class WindowsEnergy:
    def __init__(self, meta):
        self.handles = []
        self.kernel = c.WinDLL('kernel32',use_last_error=True)
        self.kernel.CreateFileW.restype = c.c_void_p
        cfg = c.WinDLL('cfgmgr32')
        guid = c.create_string_buffer(uuid.UUID('45bd8344-7ed6-49cf-a440-c276c933b053').bytes_le)
        size = c.c_ulong()
        if cfg.CM_Get_Device_Interface_List_SizeW(c.byref(size),guid,None,0):
            raise OSError('EMI enumeration failed')
        paths = c.create_unicode_buffer(size.value)
        if cfg.CM_Get_Device_Interface_ListW(guid,None,paths,size.value,0):
            raise OSError('EMI paths unavailable')
        for index,path in enumerate(paths[:].rstrip('\0').split('\0')):
            if not path:
                continue
            handle = c.c_void_p(self.kernel.CreateFileW(path,0x80000000,3,None,3,0,None))
            if handle.value == c.c_void_p(-1).value:
                meta.setdefault('emi_errors',[]).append(str(c.WinError(c.get_last_error())))
                continue
            try:
                version = int.from_bytes(self.query(handle,0,2),'little')
                length = int.from_bytes(self.query(handle,1,4),'little')
                if not 6 <= length <= 1048576:
                    raise ValueError('Unexpected EMI metadata length')
                data = self.query(handle,2,length)
                if version == 1:
                    names = [data[72:].decode('utf-16-le').rstrip('\0')]
                elif version == 2:
                    names = []
                    offset = 68
                    for channel in range(struct.unpack_from('<H',data,66)[0]):
                        unit,length = struct.unpack_from('<IH',data,offset)
                        offset += 6
                        names.append(data[offset:offset+length].decode('utf-16-le').rstrip('\0'))
                        offset += length
                else:
                    raise ValueError(f'EMI version {version}')
                self.handles.append((handle,[f'{index}.{i}.{name}' for i,name in enumerate(names)]))
            except (OSError,ValueError,struct.error) as exc:
                self.kernel.CloseHandle(handle)
                meta.setdefault('emi_errors',[]).append(str(exc))
        meta['emi_channels'] = [name for _,names in self.handles for name in names]

    def query(self, handle, code, length):
        output = c.create_string_buffer(length)
        count = c.c_ulong()
        if not self.kernel.DeviceIoControl(handle,0x224000+4*code,None,0,output,length,c.byref(count),None):
            raise c.WinError(c.get_last_error())
        return output.raw[:count.value]

    def read(self):
        result = {}
        for handle,names in self.handles:
            try:
                data = self.query(handle,3,len(names)*16)
                for name,(energy,ticks) in zip(names,struct.iter_unpack('<QQ',data)):
                    result[name] = dict(pwh=energy,ticks=ticks)
            except (OSError,struct.error) as exc:
                result.update({name:dict(error=str(exc)) for name in names})
        return result

    def close(self):
        for handle,_ in self.handles:
            self.kernel.CloseHandle(handle)


class ApplePower:
    def __init__(self, meta):
        self.meta = meta
        self.latest = {}
        self.process = subprocess.Popen(['sudo','-n','/usr/bin/powermetrics','-s','cpu_power,gpu_power',
                                         '-i','200','-b','1'],stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT,text=True)
        self.thread = threading.Thread(target=self.collect,daemon=True)
        self.thread.start()

    def collect(self):
        for line in self.process.stdout:
            match = re.search(r'(CPU|GPU) Power:\s*([\d.]+)\s*mW',line)
            if match:
                self.latest = {**self.latest,match[1]:dict(mw=float(match[2]),received_ns=time.perf_counter_ns())}
            elif not self.latest and line.strip():
                self.meta['powermetrics_message'] = line.strip()[:250]
        self.meta['powermetrics_exit'] = self.process.wait()

    def read(self):
        return self.latest

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
        self.thread.join(timeout=3)


def open_meter(meta):
    try:
        if platform.system() == 'Windows':
            return WindowsEnergy(meta)
        if platform.system() == 'Darwin':
            return ApplePower(meta)
    except (OSError,AttributeError) as exc:
        meta['meter_error'] = str(exc)


def summarize(first,last,samples):
    result = {}
    if platform.system() == 'Windows':
        for name,reading in first.items():
            end = last.get(name,{})
            if 'pwh' in reading and 'pwh' in end:
                delta = end['pwh']-reading['pwh']
                if delta>=0:
                    result[name] = delta*3.6e-9
    if platform.system() == 'Darwin':
        for domain in ('CPU','GPU'):
            previous = first.get(domain,{}).get('received_ns',0)
            points = {row[domain]['received_ns']:row[domain]['mw'] for row in samples
                      if domain in row and row[domain]['received_ns']>previous}
            ordered = sorted(points.items())
            if len(ordered)>1:
                result[domain+'_observed_interval'] = sum((b-a)*q/1e12 for (a,p),(b,q) in zip(ordered,ordered[1:]))
    return result
