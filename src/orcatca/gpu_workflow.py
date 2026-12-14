"""Create an isolated experiment, prepare inputs, tune CUDA and freeze a suite."""
from __future__ import annotations

import copy
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

from .config import load, validate
from .utils import DATA_NAME, atomic_json, atomic_text, code_digest, digest, read_json, sha256


def _copy_source(source, destination):
    for name in ('src', 'configs', 'scripts', 'assets', 'analysis', 'data', 'measured', 'docs', 'tests', 'research'):
        if (source / name).is_dir():
            shutil.copytree(source / name, destination / name,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for path in source.iterdir():
        if path.is_file() and (path.suffix in ('.toml', '.txt', '.md', '.sh', '.cff') or path.name in {'LICENSE','PROVENANCE.json','gpu_devices.json'}):
            shutil.copy2(path, destination / path.name)


def initialize(source, data_root, destination, gpu_ids=(0, 1), start=False,
               resume_setup=False, updates=12, warmup=2, timeout=1200, profile=None):
    from .control import fresh_name
    from .gpu_benchmark import inspect_devices, plan, validate_plan
    from .devices import prepare_runtime
    source, data_root, destination = map(lambda p: Path(p).expanduser().resolve(),
                                        (source, data_root, destination))
    if not (data_root / 'Annotations.csv').is_file():
        raise FileNotFoundError('DATA_ROOT must contain the full archive and Annotations.csv')
    if destination == source or destination.is_relative_to(source):
        raise ValueError('Use an isolated workspace outside the source checkout')
    if destination == data_root or destination.is_relative_to(data_root) or data_root.is_relative_to(destination):
        raise ValueError('Dataset and experiment directories must be separate')
    descriptor = destination / 'workspace.json'
    if resume_setup:
        if not descriptor.is_file():
            raise ValueError('No matching initialization record; use a new destination')
        record = read_json(descriptor)
        if record.get('format') != 'orcatca-workspace/3' or record['data_root'] != str(data_root):
            raise ValueError('Initialization dataset or workspace format differs; keep older runs with their original software')
        if record['code_sha256'] != code_digest(destination) or record['code_sha256'] != code_digest(source):
            raise ValueError('Code changed during initialization')
        if record['gpu_ids'] != list(gpu_ids):
            raise ValueError('GPU plan changed during initialization')
        if (destination / 'state/job.json').exists():
            if not start:
                raise ValueError('Training has already started; use run.sh status')
            subprocess.run(['bash', str(destination/'run.sh'), 'start', '--resume'], cwd=destination, check=True)
            return dict(workspace=str(destination), started=True, resumed=True)
        cfg = load(destination / 'configs/gpu_base.yaml')
        prepare_runtime(cfg['runtime'],gpu_ids,profile)
        hardware = inspect_devices(cfg['runtime']['gpu_ids'])
    else:
        if destination.exists():
            raise FileExistsError('Destination exists. Preserve it; use --resume-setup only for interrupted initialization.')
        cfg = load(source / 'configs/gpu.yaml')
        cfg['name'] = fresh_name('orcatca')
        binding=prepare_runtime(cfg['runtime'],gpu_ids,profile)
        hardware = inspect_devices(cfg['runtime']['gpu_ids'])
        validate(cfg)
        import tempfile
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix='.' + destination.name + '-init-', dir=destination.parent))
        _copy_source(source, staging)
        (staging / DATA_NAME).symlink_to(data_root, target_is_directory=True)
        for folder in ('results', 'runs', 'state'):
            (staging / folder).mkdir(exist_ok=True)
        atomic_text(staging / 'configs/gpu_base.yaml', yaml.safe_dump(cfg, sort_keys=False))
        record = dict(format='orcatca-workspace/3', data_root=str(data_root),
                      source=str(source), code_sha256=code_digest(source),
                      base_config_sha256=digest(cfg), gpu_ids=list(gpu_ids),
                      annotations_sha256=sha256(data_root/'Annotations.csv'),
                      hardware=hardware, device_binding=binding, python=sys.executable,
                      status='preparing', random_initialization=True)
        atomic_json(staging / 'workspace.json', record)
        staging.rename(destination)
        from .utils import sync_directory
        sync_directory(destination.parent)
    cfg = load(destination / 'configs/gpu_base.yaml')
    if digest(cfg) != record['base_config_sha256']:
        raise ValueError('Initialization configuration changed')
    if sha256(data_root/'Annotations.csv') != record['annotations_sha256']:
        raise ValueError('Archive annotations changed during initialization')
    previous = {k:os.environ.get(k) for k in ('ORCATCA_ROOT', 'PYTHONPATH')}
    os.environ['ORCATCA_ROOT'] = str(destination)
    os.environ['PYTHONPATH'] = str(destination/'src')
    lockfile = destination/'state/supervisor.lock'
    try:
        with lockfile.open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            from .logging import configure, event, close
            configure(destination/'state/logs', 'setup')
            event('setup_started', workspace=str(destination))
            for stage in ('prepare','cache'):
                event('setup_progress', stage=stage, workspace=str(destination))
                subprocess.run([sys.executable, '-m', 'orcatca.stages', stage,
                                '--config', str(destination/'configs/gpu_base.yaml')],
                               cwd=destination, env=os.environ.copy(), check=True,
                               pass_fds=(lock.fileno(),))
            plan_path = destination/'gpu_plan.json'
            if plan_path.exists():
                selected = read_json(plan_path)
                validate_plan(destination,cfg,selected,cfg['runtime']['gpu_ids'])
            else:
                out=destination/'state'/'benchmarks'/'tune'
                if not out.exists() and (destination/'benchmarks'/'tune').exists():
                    out=destination/'benchmarks'/'tune'
                event('setup_progress', stage='benchmark', workspace=str(destination))
                selected=plan(destination, destination/'configs/gpu_base.yaml', out,
                              cfg['runtime']['gpu_ids'], updates=updates,warmup=warmup,timeout=timeout,
                              lock_fd=lock.fileno(), resume=out.exists())
                atomic_json(plan_path,selected)
            frozen = copy.deepcopy(cfg)
            frozen['runtime'].update({k:v for k,v in selected['recommended'].items()
                                      if k != 'aggregate_windows_per_second'})
            validate(frozen)
            final_path=destination/'configs/gpu_run.yaml'
            atomic_text(final_path, yaml.safe_dump(frozen, sort_keys=False))
            record.update(status='ready', final_config_sha256=digest(frozen),
                          plan_sha256=sha256(plan_path))
            atomic_json(descriptor,record)
            event('setup_complete', workspace=str(destination))
        if start:
            subprocess.run([sys.executable,'-m','orcatca','start','--config',str(final_path),
                            '--evaluate-holdouts'], cwd=destination,env=os.environ.copy(),check=True)
        print(f'Workspace: {destination}\nConfig: {final_path}\nPlan: {plan_path}',flush=True)
        return dict(workspace=str(destination),config=str(final_path),plan=str(plan_path),started=start)
    except BaseException as exc:
        from .logging import event
        event('setup_failed', level='ERROR', error=type(exc).__name__, reason=str(exc))
        raise
    finally:
        from .logging import close
        close()
        for key,value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
