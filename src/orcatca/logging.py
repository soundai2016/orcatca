"""Per-process logs and deduplicated Python warnings."""
from __future__ import annotations
from collections import Counter
import os
from pathlib import Path
import sys
import time
import warnings
from loguru import logger
_counts = Counter()
_original = warnings.showwarning
_directory = None
_role = None
_progress = {}

def _warning(message, category, filename, lineno, file=None, line=None):
    key = (category.__name__, str(message), filename, lineno)
    _counts[key] += 1
    if _counts[key] == 1:
        from .ascend_policy import trusted_owner_notice
        notice = trusted_owner_notice(message, filename)
        if notice is not None:
            event('cann_owner_notice', **notice)
        else:
            event('python_warning', level='WARNING', category=key[0], message=key[1], file=filename, line=lineno)

def configure(directory: Path, role='main', rank=0, console=True):
    global _directory, _role
    _directory, _role = directory, role
    _progress.clear()
    directory.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.configure(extra={'role': role, 'rank': rank, 'gpu': os.environ.get('ORCATCA_GPU_TOKEN', '')})
    stem = f'{role}.r{rank}.p{os.getpid()}'
    opts = dict(enqueue=True, backtrace=False, diagnose=False, encoding='utf-8')
    fmt = '{time:YYYY-MM-DD HH:mm:ss.SSS!UTC} | {level:<8} | r{extra[rank]} p{process.id} | {message} | {extra}'
    logger.add(directory / (stem + '.log'), format=fmt, rotation='20 MB', retention=5, compression='gz', **opts)
    logger.add(directory / (stem + '.jsonl'), serialize=True, rotation='20 MB', retention=5, compression='gz', **opts)
    if console:
        logger.add(sys.stderr, format=fmt, diagnose=False, colorize=False, enqueue=True)
    _counts.clear()
    warnings.showwarning = _warning
    return logger

def event(name, level='INFO', **values):
    logger.bind(event=name, **values).log(level, '{}', name)
    if _directory is None or _role not in {'prepare', 'cache', 'audit', 'evaluate', 'setup', 'benchmark'}:
        return
    if name.endswith('_started') or name.endswith('_progress') or name.endswith('_complete') or name.endswith('_reused') or name.endswith('_failed'):
        from .utils import atomic_json, process_identity
        done = next((values[k] for k in ('processed','checked','windows','completed') if k in values), None)
        total = next((values[k] for k in ('total','clips','expected') if k in values), None)
        now = time.time()
        key = name.rsplit('_', 1)[0]
        if key not in _progress or name.endswith('_started'):
            _progress[key] = (now, done or 0)
        began, initial = _progress[key]
        elapsed = max(0., now-began)
        rate = (done-initial)/elapsed if isinstance(done,(int,float)) and elapsed>0 and done>initial else None
        eta = max(0,total-done)/rate if rate and isinstance(total,(int,float)) else None
        atomic_json(_directory.parent / f'{_role}_progress.json', dict(event=name, updated=now,
            pid=os.getpid(), process=process_identity(os.getpid()), done=done,total=total,
            elapsed_seconds=elapsed, units_per_second=rate, eta_seconds=eta, details=values))

def close():
    global _directory, _role
    for (category, message, filename, lineno), count in _counts.items():
        if count > 1:
            event('repeated_warning', category=category, message=message, file=filename, line=lineno, count=count)
    warnings.showwarning = _original
    logger.complete()
    logger.remove()
    _directory = _role = None
