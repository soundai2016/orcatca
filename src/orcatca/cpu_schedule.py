"""Run independent fitted models in disjoint CPU groups after shared preparation."""

from collections import deque
import os
import subprocess
import sys
import time


def run_commands(commands, root, groups, threads, lock_fd, stopfile, progress):
    pending = deque(commands)
    active = {}
    complete = 0
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS='1',
        NUMEXPR_NUM_THREADS='1',
        OMP_DYNAMIC='FALSE',
        KMP_BLOCKTIME='0',
    )
    try:
        while pending or active:
            stopping = stopfile.exists()
            for slot, cpus in enumerate(groups):
                if not stopping and pending and slot not in active:
                    label, command = pending.popleft()
                    launch = [
                        sys.executable,
                        '-m',
                        'orcatca.cpu_exec',
                        '--cpus',
                        ','.join(map(str, cpus)),
                        '--',
                        *command,
                    ]
                    child = subprocess.Popen(launch, cwd=root, env=env, pass_fds=(lock_fd,))
                    active[slot] = (child, label)
                    progress(
                        'cpu_training',
                        completed=complete,
                        pending=len(pending),
                        active=[v[1] for v in active.values()],
                    )
            for slot, (child, label) in list(active.items()):
                rc = child.poll()
                if rc is None:
                    continue
                del active[slot]
                if rc == 20 and stopfile.exists():
                    continue
                if rc:
                    raise RuntimeError(f'CPU fit failed: {label}, exit {rc}')
                complete += 1
            if stopping and not active:
                raise InterruptedError('CPU jobs stopped after completed epochs')
            if active:
                time.sleep(0.25)
    finally:
        for child, _ in active.values():
            if child.poll() is None:
                child.terminate()
        for child, _ in active.values():
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def train_suite(root, cfg, config, resume, lock_fd, stopfile, progress):
    jobs = cfg['runtime'].get('cpu_jobs', 1)
    threads = cfg['runtime']['threads']
    groups = cfg['runtime'].get('cpu_affinity_groups') or [[] for _ in range(jobs)]
    commands = []
    for fold in range(cfg['experiment']['folds']):
        for method in cfg['experiment']['methods']:
            for seed in cfg['experiment']['seeds']:
                label = f'fold{fold:02d}/{method}_s{seed}'
                command = [
                    sys.executable,
                    '-m',
                    'orcatca.train',
                    '--config',
                    config,
                    '--fold',
                    str(fold),
                    '--method',
                    method,
                    '--seed',
                    str(seed),
                ]
                if resume:
                    command.append('--resume')
                commands.append((label, command))
    run_commands(commands, root, groups, threads, lock_fd, stopfile, progress)
