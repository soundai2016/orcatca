"""Bind physical GPU indices to CUDA UUIDs before initialization."""
from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid as uuid_module

PROFILE = 'rtx6000_ada_dual'
PROFILES = (PROFILE, 'generic')
BINDING_ENV = 'ORCATCA_DEVICE_BINDING'
TOKEN_ENV = 'ORCATCA_GPU_TOKEN'
UUID = re.compile(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\Z')


def canonical_uuid(value):
    """Accept CUDA's bare UUID and nvidia-smi's GPU-prefixed representation."""
    text=str(value).strip()
    if text.lower().startswith('gpu-'):
        text=text[4:]
    try:
        return 'GPU-'+str(uuid_module.UUID(text))
    except ValueError as exc:
        raise ValueError('CUDA returned an unrecognized GPU UUID') from exc


def canonical_name(value):
    return re.sub(r'^nvidia\s+','',re.sub(r'\s+',' ',str(value).strip().lower()))


def parse_inventory(text):
    rows=[]
    for cells in csv.reader(io.StringIO(text)):
        if not cells or not any(c.strip() for c in cells):
            continue
        if len(cells)!=5:
            raise ValueError('Unexpected nvidia-smi device table; expected index, UUID, name, PCI address and memory')
        index,uuid,name,bus,memory=[c.strip() for c in cells]
        if not index.isdigit() or not UUID.fullmatch(uuid) or not name or not re.fullmatch(r'[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]',bus):
            raise ValueError('nvidia-smi did not provide a complete physical device identity')
        try:
            mib=int(memory)
        except ValueError as exc:
            raise ValueError('nvidia-smi did not provide usable device memory') from exc
        if mib<=0:
            raise ValueError('Invalid GPU memory capacity')
        rows.append(dict(physical_index=int(index),uuid=canonical_uuid(uuid),name=name,
                         pci_bus_id=bus.upper(),memory_total_mib=mib))
    if not rows or any(len({r[k] for r in rows})!=len(rows) for k in ('physical_index','uuid','pci_bus_id')):
        raise ValueError('GPU inventory is empty or contains duplicate identities')
    return rows


def inventory():
    executable=shutil.which('nvidia-smi')
    if executable is None and Path('/usr/lib/wsl/lib/nvidia-smi').is_file():
        executable='/usr/lib/wsl/lib/nvidia-smi'
    if executable is None:
        raise RuntimeError('nvidia-smi was not found; check the Windows NVIDIA driver and WSL GPU access')
    try:
        result=subprocess.run([executable,'--query-gpu=index,uuid,name,pci.bus_id,memory.total',
            '--format=csv,noheader,nounits'],check=True,capture_output=True,text=True,timeout=20)
    except (subprocess.SubprocessError,OSError) as exc:
        raise RuntimeError('Could not query NVIDIA physical identities; no automatic device substitution is allowed') from exc
    return parse_inventory(result.stdout)


def select_devices(rows, physical_indices=(0,1), profile=PROFILE):
    indices=list(physical_indices)
    if not indices or any(type(i) is not int or i<0 for i in indices) or len(set(indices))!=len(indices):
        raise ValueError('Physical GPU indices must be distinct nonnegative integers')
    if profile not in PROFILES:
        raise ValueError('Unknown GPU profile')
    by_index={r['physical_index']:r for r in rows}
    missing=[i for i in indices if i not in by_index]
    if missing:
        raise ValueError(f'Requested physical GPUs are missing: {missing}')
    selected=[copy.deepcopy(by_index[i]) for i in indices]
    binding=dict(format='orcatca-gpu-binding/1',profile=profile,
                 physical_indices=indices,devices=selected)
    validate_binding(binding)
    return binding


def validate_binding(binding):
    if not isinstance(binding,dict) or binding.get('format')!='orcatca-gpu-binding/1' or binding.get('profile') not in PROFILES:
        raise ValueError('Unsupported physical GPU binding')
    indices = binding.get('physical_indices', [])
    rows = binding.get('devices', [])
    if (not isinstance(indices,list) or not indices or any(type(i) is not int or i<0 for i in indices)
            or len(set(indices))!=len(indices) or not isinstance(rows,list) or len(rows)!=len(indices)):
        raise ValueError('Malformed physical GPU binding')
    for i,r in zip(indices,rows):
        if (not isinstance(r,dict) or r.get('physical_index')!=i
                or not UUID.fullmatch(str(r.get('uuid',''))) or not isinstance(r.get('name'),str)
                or not re.fullmatch(r'[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]',str(r.get('pci_bus_id','')))
                or type(r.get('memory_total_mib')) is not int or r['memory_total_mib']<=0):
            raise ValueError('Incomplete physical GPU binding')
    if len({r['uuid'] for r in rows})!=len(rows) or len({r['pci_bus_id'].upper() for r in rows})!=len(rows):
        raise ValueError('Physical GPU identities must be distinct')
    if binding['profile']==PROFILE:
        if len(rows)!=2 or any('rtx 6000 ada' not in r['name'].lower() for r in rows):
            raise ValueError('rtx6000_ada_dual requires exactly two NVIDIA RTX 6000 Ada GPUs; another GPU will not be substituted')
        # The 48 GB profile exposes about 46068 MiB under WSL.
        if any(r['memory_total_mib']<40*1024 for r in rows):
            raise ValueError('RTX 6000 Ada profile requires at least 40 GiB of reported memory per card')
    return binding


def apply_binding(binding, *, environ=None, current=None):
    """Validate recorded physical identities, then set the exact UUID visibility."""
    validate_binding(binding)
    env=os.environ if environ is None else environ
    current=inventory() if current is None else current
    available={r['physical_index']:r for r in current}
    fields=('uuid','name','pci_bus_id','memory_total_mib')
    for expected in binding['devices']:
        actual=available.get(expected['physical_index'])
        if actual is None or any(actual[k]!=expected[k] for k in fields):
            raise ValueError('Frozen physical GPU identity changed; use the recorded devices or create a new experiment')
    tokens=[r['uuid'] for r in binding['devices']]
    child=env.get(TOKEN_ENV)
    if child is not None:
        if child not in tokens:
            raise ValueError('Worker GPU is outside the frozen physical binding')
        tokens=[child]
    mask=','.join(tokens)
    torch=sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized() and env.get('CUDA_VISIBLE_DEVICES')!=mask:
        raise RuntimeError('CUDA was already initialized under a different mask; start a new process')
    env['CUDA_VISIBLE_DEVICES']=mask
    env['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    env[BINDING_ENV]=json.dumps(binding,sort_keys=True,separators=(',',':'))
    return mask


def bind_runtime(runtime):
    """Restore a frozen suite/worker binding; CPU execution never queries GPUs."""
    if runtime.get('device')!='cuda':
        return None
    binding=runtime.get('device_binding')
    if binding is None:
        if runtime.get('gpu_profile'):
            raise ValueError('CUDA profile is not bound to physical GPUs; use gpu-init or a fresh start first')
        return None  # Generic programmatic runtimes without a declared physical profile.
    return apply_binding(binding)


def prepare_runtime(runtime, physical_indices=None, profile=None):
    """Resolve a template once, or restore the exact previously frozen binding."""
    if runtime.get('device')!='cuda':
        raise ValueError('Physical GPU binding requires a CUDA runtime')
    binding=runtime.get('device_binding')
    if binding is None:
        indices=physical_indices if physical_indices is not None else runtime.get('physical_gpu_ids',[0,1])
        chosen_profile=profile or runtime.get('gpu_profile',PROFILE)
        binding=select_devices(inventory(),indices,chosen_profile)
    else:
        validate_binding(binding)
        if physical_indices is not None and list(physical_indices)!=binding['physical_indices']:
            raise ValueError('Requested physical GPUs differ from the frozen binding')
        if profile is not None and profile!=binding['profile']:
            raise ValueError('Requested GPU profile differs from the frozen binding')
    runtime.update(device_binding=binding,gpu_profile=binding['profile'],
                   physical_gpu_ids=binding['physical_indices'],gpu_ids=list(range(len(binding['devices']))))
    apply_binding(binding)
    return binding


def active_binding():
    value=os.environ.get(BINDING_ENV)
    return validate_binding(json.loads(value)) if value else None


def compute_probe(binding):
    """Run a tiny exact FP32 CUDA matrix product on each selected card only."""
    import torch
    from .runtime import configure_cuda_precision
    configure_cuda_precision('fp32')
    expected=(torch.arange(8,dtype=torch.float32)*64+28).reshape(8,1).repeat(1,8)
    checks=[]
    for logical,physical in enumerate(binding['devices']):
        with torch.cuda.device(logical):
            a=torch.arange(64,dtype=torch.float32,device=f'cuda:{logical}').reshape(8,8)
            b=torch.ones((8,8),dtype=torch.float32,device=f'cuda:{logical}')
            value=a@b
            torch.cuda.synchronize(logical)
            actual=value.cpu()
            maximum=float((actual-expected).abs().max())
            if not torch.equal(actual,expected):
                raise RuntimeError(f'FP32 CUDA compute probe failed on physical GPU {physical["physical_index"]}')
            checks.append(dict(physical_index=physical['physical_index'],uuid=physical['uuid'],
                visible_ordinal=logical,status='passed',operation='8x8 FP32 matrix product',
                max_absolute_error=maximum,throughput_measured=False))
            del a,b,value,actual
            torch.cuda.empty_cache()
    return checks


def check(physical_indices=(0,1),profile=PROFILE,check_runtime=True):
    prior=os.environ.get('CUDA_VISIBLE_DEVICES')
    binding=select_devices(inventory(),physical_indices,profile)
    apply_binding(binding)
    result=dict(status='physical_binding_verified',binding=binding,
        inherited_cuda_visible_devices=prior,selected_cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
        cuda_runtime_checked=False,cuda_compute_checked=False)
    if check_runtime:
        from .gpu_benchmark import inspect_devices
        result['runtime']=inspect_devices(list(range(len(binding['devices']))))
        result['compute_checks']=compute_probe(binding)
        result.update(status='ready',cuda_runtime_checked=True,cuda_compute_checked=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpus',type=int,nargs='+',default=[0,1],help='Physical indices shown by nvidia-smi')
    p.add_argument('--profile',choices=PROFILES,default=PROFILE)
    p.add_argument('--check-runtime',action='store_true',help='Also verify the selected GPUs through PyTorch')
    p.add_argument('--output',type=Path,help='Write the JSON report to this file')
    a=p.parse_args()
    try:
        result=check(a.gpus,a.profile,a.check_runtime)
        if a.output:
            from .utils import atomic_json
            atomic_json(a.output,result)
        print(json.dumps(result,indent=2))
    except Exception as exc:
        result=dict(status='failed',error=type(exc).__name__,message=str(exc))
        if a.output:
            from .utils import atomic_json
            atomic_json(a.output,result)
        print(json.dumps(result,indent=2))
        return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
