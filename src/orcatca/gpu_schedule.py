"""Independent GPU fits with bounded concurrency and owned-process cleanup."""
from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import subprocess
import sys
import time


def device_tokens(gpu_ids, environ=None):
    """Map visible ordinals to the parent's CUDA mask (including GPU UUIDs)."""
    env = os.environ if environ is None else environ
    ids = list(gpu_ids)
    if not ids or any(type(i) is not int or i < 0 for i in ids) or len(ids) != len(set(ids)):
        raise ValueError('GPU IDs must be distinct nonnegative visible ordinals')
    mask = env.get('CUDA_VISIBLE_DEVICES')
    if mask is None:
        return [str(i) for i in ids]
    tokens = [s.strip() for s in mask.split(',') if s.strip()]
    if '-1' in tokens or any(i >= len(tokens) for i in ids):
        raise ValueError('Requested GPU is outside CUDA_VISIBLE_DEVICES')
    return [tokens[i] for i in ids]


def child_environment(token, threads, slot):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(token), ORCATCA_GPU_SLOT=str(slot),
               ORCATCA_GPU_TOKEN=str(token), CUDA_DEVICE_ORDER='PCI_BUS_ID',
               OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
               PYTHONUNBUFFERED='1', TORCH_DEVICE_BACKEND_AUTOLOAD='0',
               CUBLAS_WORKSPACE_CONFIG=':4096:8')
    for key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE',
                'MASTER_ADDR', 'MASTER_PORT'):
        env.pop(key, None)
    return env


def run_commands(commands, root, gpu_ids, jobs_per_device, threads, lock_fd,
                 stopfile, progress, phase='gpu_training'):
    """Keep workers in the supervisor session so a stop reaches all child processes."""
    if jobs_per_device < 1 or threads < 1:
        raise ValueError('Concurrency and thread count must be positive')
    commands = list(commands)
    labels = [label for label, _ in commands]
    if len(labels) != len(set(labels)):
        raise ValueError('A fit was scheduled more than once')
    tokens = device_tokens(gpu_ids)
    from .devices import active_binding
    binding=active_binding()
    physical={r['uuid']:r['physical_index'] for r in binding['devices']} if binding else {}
    slots = [(gpu, token) for _ in range(jobs_per_device)
             for gpu, token in zip(gpu_ids, tokens)]
    pending = deque(commands)
    active = {}
    completed = 0
    stopfile = Path(stopfile)

    def report():
        progress(phase, completed=completed, pending=len(pending),
                 active=[v[1] for v in active.values()],
                 devices={v[1]: physical.get(slots[k][1],slots[k][0]) for k,v in active.items()},
                 device_uuid={v[1]:slots[k][1] for k,v in active.items()})

    report()
    try:
        while pending or active:
            stopping = stopfile.exists()
            for slot, (_, token) in enumerate(slots):
                if not stopping and pending and slot not in active:
                    label, command = pending.popleft()
                    kwargs = dict(cwd=root, env=child_environment(token, threads, slot))
                    if lock_fd is not None:
                        kwargs['pass_fds'] = (lock_fd,)
                    child = subprocess.Popen(command, **kwargs)
                    active[slot] = (child, label)
                    from .logging import event
                    event('fit_dispatched', fit=label, gpu=physical.get(token, slots[slot][0]), pid=child.pid)
                    report()
            for slot, (child, label) in list(active.items()):
                rc = child.poll()
                if rc is None:
                    continue
                del active[slot]
                if rc == 20 and stopfile.exists():
                    continue
                if rc:
                    raise RuntimeError(f'GPU fit failed: {label}, exit {rc}; no precision fallback')
                if not stopfile.exists():
                    completed += 1
                from .logging import event
                event('fit_process_exited', fit=label, returncode=rc, completed=completed)
                report()
            if stopfile.exists() and not active:
                raise InterruptedError('GPU jobs stopped after completed epochs')
            if active:
                time.sleep(.2)
    finally:
        for child, _ in active.values():
            if child.poll() is None:
                child.terminate()
        deadline = time.monotonic() + 10
        for child, _ in active.values():
            try:
                child.wait(timeout=max(.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def train_suite(root, cfg, config, resume, lock_fd, stopfile, progress):
    runtime = cfg['runtime']
    from .devices import bind_runtime
    bind_runtime(runtime)
    commands = []
    for fold in range(cfg['experiment']['folds']):
        for method in cfg['experiment']['methods']:
            for seed in cfg['experiment']['seeds']:
                label = f'fold{fold:02d}/{method}_s{seed}'
                command = [sys.executable, '-m', 'orcatca.train', '--config', str(config),
                           '--fold', str(fold), '--method', method, '--seed', str(seed)]
                if resume:
                    command.append('--resume')
                commands.append((label, command))
    run_commands(commands, root, runtime['gpu_ids'],
                 runtime['gpu_jobs_per_device'], runtime['threads'],
                 lock_fd, stopfile, progress)
