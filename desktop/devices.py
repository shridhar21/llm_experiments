import os
import platform


def configure(torch, cfg, device, dtype):
    cuda = torch.cuda.is_available() and not torch.version.hip
    mps = torch.backends.mps.is_available()
    if device == 'auto':
        device = 'cuda' if cuda else 'mps' if mps else 'cpu'
    if device == 'cuda' and not cuda or device == 'mps' and not mps:
        raise SystemExit(f'Requested backend unavailable: {device}')
    identifier = None
    name = platform.processor() or platform.machine()
    if device == 'cuda':
        props = torch.cuda.get_device_properties(0)
        name = props.name
        raw_uuid = getattr(props, 'uuid', None)
        if raw_uuid:
            identifier = 'GPU-' + str(raw_uuid).removeprefix('GPU-')
        dtype = dtype or ('bfloat16' if torch.cuda.is_bf16_supported(including_emulation=False) else 'float16')
    elif device == 'mps':
        name = getattr(torch.backends.mps,'get_name',lambda: 'Apple MPS')()
        dtype = dtype or 'float16'
    cfg.update(device=device, hardware=name, system=platform.platform(), device_uuid=identifier,
               dtype=dtype or 'float32', mps_fallback=os.getenv('PYTORCH_ENABLE_MPS_FALLBACK','0'))
    print('Execution device',device,name,cfg['dtype'],flush=True)
    return identifier


def sync(torch, device):
    if device == 'cuda':
        torch.cuda.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()
