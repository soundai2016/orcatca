"""OrcaTCA command line."""

from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from . import __version__
from .utils import atomic_json, project_root, output_path


def _gpu_options(parser, *, tune=True):
    parser.add_argument(
        '--gpus', type=int, nargs='+', default=[0, 1], help='Physical indices shown by nvidia-smi'
    )
    parser.add_argument(
        '--profile', choices=['rtx6000_ada_dual', 'generic'], default=None if tune else 'rtx6000_ada_dual'
    )
    if tune:
        parser.add_argument('--updates', type=int, default=12)
        parser.add_argument('--warmup', type=int, default=2)
        parser.add_argument('--timeout', type=int, default=1200)


@contextmanager
def _supervisor_lock(root):
    lock = output_path(root, 'state/supervisor.lock')
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield stream


def build_parser():
    parser = argparse.ArgumentParser(
        prog='orcatca', description='Killer whale detection across recording collections'
    )
    parser.add_argument('--version', action='version', version=__version__)
    sub = parser.add_subparsers(dest='command', required=True)
    item = sub.add_parser('start', help='Start or resume a training run')
    item.add_argument('--config')
    group = item.add_mutually_exclusive_group()
    group.add_argument('--resume', action='store_true')
    group.add_argument(
        '--fresh', action='store_true', help='Create an empty suite and randomly initialize every model'
    )
    item.add_argument('--pilot', action='store_true')
    item.add_argument('--evaluate-holdouts', action='store_true')
    item = sub.add_parser('supplement', help='Prepare additional fits for an existing suite')
    item.add_argument('--source', required=True, help='Completed local source suite')
    item.add_argument('--pilot', action='store_true')
    item.add_argument('--with-baselines', action='store_true')
    item.add_argument('--evaluate-holdouts', action='store_true')
    item.add_argument('--prepare-only', action='store_true')
    item = sub.add_parser('analyze', help='Compare collections using saved scores')
    item.add_argument('--source', required=True, help='Result suite directory or report ZIP')
    item.add_argument('--output')
    item.add_argument('--reference')
    item.add_argument(
        '--expect-trace', help='Verify settings and every consumed input against a completed analysis.json'
    )
    item.add_argument(
        '--methods',
        nargs='+',
        default=[
            'binary', 'coarse', 'three-class', 'fine',
        ],
    )
    item.add_argument('--repeats', type=int, default=1000)
    item.add_argument('--crossfit-repeats', type=int, default=5)
    item.add_argument('--seed', type=int, default=20261029)
    item = sub.add_parser('review', help='Select anonymous windows for listening')
    item.add_argument('--source', required=True)
    item.add_argument('--output')
    item.add_argument('--reference')
    item.add_argument('--count', type=int, default=240)
    item.add_argument('--export-audio', action='store_true')
    sub.add_parser('status')
    item = sub.add_parser('progress', help='Live setup, fit, batch and ETA summary')
    item.add_argument('--watch', action='store_true')
    item.add_argument('--interval', type=int, default=10)
    item.add_argument('--json', action='store_true')
    item = sub.add_parser('stop')
    item.add_argument('--now', action='store_true')
    item = sub.add_parser('logs')
    item.add_argument('--stage', choices=['setup', 'prepare', 'cache', 'audit', 'evaluate', 'supervisor'])
    item.add_argument('--fit', help='fold00/binary_s17')
    item.add_argument('--lines', type=int, default=80)
    item.add_argument('--once', action='store_true')
    item = sub.add_parser('report', help='Package a completed run')
    item.add_argument('--name')
    item = sub.add_parser('evaluate', help='Apply saved thresholds to a holdout')
    item.add_argument('--name')
    item.add_argument('--confirm-holdout', action='store_true')
    item = sub.add_parser('compare')
    item.add_argument('--a', required=True)
    item.add_argument('--b', required=True)
    item.add_argument('--role', default='holdout', choices=['holdout', 'calibration', 'select_best'])
    item.add_argument('--unit', default='block', choices=['block', 'recording'])
    item.add_argument('--repeats', type=int, default=2000)
    item.add_argument('--metric', default='macro_pauc', choices=['auc', 'macro_auc', 'macro_pauc'])
    item.add_argument('--max-fpr', type=float, default=0.1)
    for command in ('prepare', 'smoke'):
        sub.add_parser(command).add_argument('--config', default='configs/full.yaml')
    item = sub.add_parser('gpu-init', help='Prepare and tune a new isolated CUDA workspace')
    _gpu_options(item)
    item.add_argument('--data-root', type=Path, required=True)
    item.add_argument('--destination', type=Path, default=Path.home() / 'runs/orcatca-gpu25')
    item.add_argument('--start', action='store_true')
    item.add_argument('--resume-setup', action='store_true')
    item = sub.add_parser('gpu-plan', help='Tune using prepared source-training inputs')
    _gpu_options(item)
    item.add_argument('--config', type=Path, required=True)
    item.add_argument('--out', type=Path, required=True)
    item.add_argument('--resume', action='store_true')
    item.add_argument('--jobs', type=int, nargs='+', default=[1, 2])
    item.add_argument('--workers', type=int, nargs='+', default=[2, 4])
    item.add_argument(
        '--precisions', nargs='+', choices=['fp32', 'tf32', 'bf16'], default=['fp32', 'tf32', 'bf16']
    )
    item = sub.add_parser('gpu-check', help='Verify physical GPU selection and the CUDA runtime')
    _gpu_options(item, tune=False)
    item.add_argument('--output', type=Path)
    item = sub.add_parser('eta', help='Estimate remaining work from recorded epochs')
    item.add_argument('--run', type=Path)
    item.add_argument('--output', type=Path)
    item = sub.add_parser('level-test', help='Frozen-threshold digital recording-level sensitivity')
    item.add_argument('--name')
    item.add_argument('--output', type=Path)
    item.add_argument('--method', default='binary')
    item.add_argument('--gains', type=float, nargs='+', default=[-12, -6, 0, 6, 12])
    for command in ('export', 'acoustics'):
        item = sub.add_parser(command)
        item.add_argument('--name')
        item.add_argument('--output', type=Path)
    return parser


def main():
    args = build_parser().parse_args()
    from .config import objective_key
    if hasattr(args, "method"):
        args.method = objective_key(args.method)
    if hasattr(args, "methods"):
        args.methods = [objective_key(m) for m in args.methods]
    if getattr(args, "fit", None):
        parts = args.fit.split("/")
        if len(parts) == 2 and "_s" in parts[1]:
            method, seed = parts[1].rsplit("_s", 1)
            args.fit = parts[0] + "/" + objective_key(method) + "_s" + seed
    root = project_root()
    try:
        if args.command == 'gpu-check':
            from .devices import check

            try:
                result = check(args.gpus, args.profile, True)
            except Exception as exc:
                if args.output:
                    atomic_json(args.output, dict(status='failed', error=type(exc).__name__, message=str(exc)))
                raise
            if args.output:
                atomic_json(args.output, result)
            print(json.dumps(result, indent=2))
        elif args.command == 'gpu-init':
            from .gpu_workflow import initialize

            print(
                json.dumps(
                    initialize(
                        root,
                        args.data_root,
                        args.destination,
                        args.gpus,
                        args.start,
                        args.resume_setup,
                        args.updates,
                        args.warmup,
                        args.timeout,
                        profile=args.profile,
                    ),
                    indent=2,
                )
            )
        elif args.command == 'gpu-plan':
            from .gpu_benchmark import plan
            from .logging import configure

            configure(root / 'state/logs', 'benchmark')
            with _supervisor_lock(root) as stream:
                print(
                    json.dumps(
                        plan(
                            root,
                            args.config,
                            args.out,
                            args.gpus,
                            args.jobs,
                            args.workers,
                            args.precisions,
                            args.updates,
                            args.warmup,
                            args.timeout,
                            lock_fd=stream.fileno(),
                            physical_gpus=args.gpus,
                            profile=args.profile,
                            resume=args.resume,
                        ),
                        indent=2,
                    )
                )
        elif args.command == 'eta':
            from .eta import estimate
            from .control import _job

            name = (_job(root) or {}).get('suite_name')
            if not name and (root / 'configs/gpu_run.yaml').is_file():
                from .config import load

                name = load(root / 'configs/gpu_run.yaml')['name']
            run = args.run or (root / 'runs' / name if name else None)
            if run is None:
                raise ValueError('Supply --run or start a suite first')
            result = estimate(run, root)
            if args.output:
                atomic_json(args.output, result)
            print(json.dumps(result, indent=2))
        elif args.command in ('level-test', 'export', 'acoustics'):
            from .control import _job

            name = args.name or (_job(root) or {}).get('suite_name')
            if not name:
                raise ValueError('Supply --name or start a suite first')
            if args.command == 'level-test':
                from .level_test import run

                print(run(root, name, args.output, args.gains, args.method))
            elif args.command == 'export':
                from .evidence import export_run

                print(export_run(root, name, args.output))
            else:
                from .acoustics import export_cases

                print(export_cases(root, name, args.output))
        elif args.command == 'supplement':
            from .supplement import create

            config = create(root, args.source, args.pilot, args.with_baselines)
            print('Frozen request:', config, flush=True)
            if not args.prepare_only:
                from .control import start

                start(config, evaluate_holdouts=args.evaluate_holdouts)
        elif args.command == 'analyze':
            from .analysis import run

            print(
                run(
                    root,
                    args.source,
                    args.output,
                    args.methods,
                    args.repeats,
                    args.crossfit_repeats,
                    args.seed,
                    args.reference,
                    args.expect_trace,
                )
            )
        elif args.command == 'review':
            from .review import create

            print(create(root, args.source, args.output, args.count, args.export_audio, args.reference))
        elif args.command == 'start':
            from .control import start
            from .control import _job

            config = root / (args.config or ('configs/pilot.yaml' if args.pilot else 'configs/full.yaml'))
            if args.resume and args.config is None and not args.pilot:
                job = _job(root)
                if not job:
                    raise ValueError('No current-release request to resume; use --fresh')
                config = Path(job['config'])
            start(config, args.resume, args.evaluate_holdouts, args.fresh)
        elif args.command == 'progress':
            from .progress import monitor

            monitor(root, args.watch, args.interval, args.json)
        elif args.command == 'status':
            from .control import status

            status()
        elif args.command == 'stop':
            from .control import stop

            stop(args.now)
        elif args.command == 'logs':
            path = root / 'state/bootstrap.log'
            candidates = []
            if args.fit:
                from .control import _job

                name = (_job(root) or {}).get('suite_name')
                if not name:
                    raise ValueError('No current suite')
                directory = output_path(root, Path('runs') / name / args.fit / 'logs')
                candidates = list(directory.glob('train*.log'))
            elif args.stage or not path.exists():
                candidates = list((root / 'state/logs').glob(f'{args.stage or "*"}.r*.log'))
            if candidates:
                path = max(candidates, key=lambda p: p.stat().st_mtime_ns)
            elif args.stage or args.fit:
                raise FileNotFoundError('No matching log yet')
            if not path.exists():
                raise FileNotFoundError('No log yet')
            cmd = ['tail', '-n', str(max(1, args.lines))]
            if not args.once:
                cmd.append('-F')
            subprocess.run(cmd + [str(path)], check=False)
        elif args.command == 'report':
            from .results import pack
            from .control import _job

            name = args.name or (_job(root) or {}).get('suite_name', 'semantic')
            print(pack(root, name))
        elif args.command == 'compare':
            from .results import compare

            print(
                json.dumps(
                    compare(
                        root, args.a, args.b, args.repeats, args.role, args.unit, args.metric, args.max_fpr
                    ),
                    indent=2,
                )
            )
        elif args.command in ('prepare', 'evaluate'):
            with _supervisor_lock(root):
                if args.command == 'prepare':
                    from .config import load
                    from .data import prepare
                    from .logging import configure, close

                    configure(root / 'state/logs', 'prepare')
                    try:
                        prepare(root, load(root / args.config)['data'])
                    finally:
                        close()
                else:
                    from .results import evaluate_all
                    from .control import _job

                    name = args.name or (_job(root) or {}).get('suite_name', 'semantic')
                    evaluate_all(root, name, args.confirm_holdout)
        elif args.command == 'smoke':
            from .config import load

            cfg = load(root / args.config)
            subprocess.run(
                [
                    sys.executable,
                    '-m',
                    'torch.distributed.run',
                    '--standalone',
                    '--nnodes=1',
                    f"--nproc-per-node={cfg['runtime']['nproc']}",
                    '-m',
                    'orcatca.smoke',
                    '--config',
                    str(root / args.config),
                ],
                check=True,
            )
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    return 0
