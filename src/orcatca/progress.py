"""Live view; completed epochs and in-flight batches are separate."""
from __future__ import annotations
import json
import time
from pathlib import Path
from .utils import read_json, process_identity


def _read(path):
    return read_json(path) if path.is_file() else None


def snapshot(root):
    from .control import _job, is_live
    from .eta import estimate
    root=Path(root).resolve()
    job=_job(root)
    active=is_live(job)
    state=_read(root/'state/status.json') or {}
    if not active and state.get('status') in {'starting','running'}:
        state=dict(state,status='interrupted')
    stages={}
    for role in ('setup','prepare','cache','audit','benchmark','evaluate'):
        row=_read(root/f'state/{role}_progress.json')
        if row:
            row['active']=bool(row.get('pid') and row.get('process') and process_identity(row['pid'])==row['process'])
            row['age_seconds']=max(0,time.time()-row.get('updated',time.time()))
            stages[role]=row
    workspace=_read(root/'workspace.json') or {}
    name=job.get('suite_name') if job else None
    if not name and (root/'configs/gpu_run.yaml').is_file():
        import yaml
        name=yaml.safe_load((root/'configs/gpu_run.yaml').read_text())['name']
    result=dict(workspace=str(root), active=active, suite=name,status=state,setup_status=workspace.get('status'),stages=stages,eta=None)
    if name and ((root/'runs'/name/'config.yaml').is_file() or (root/'configs/gpu_run.yaml').is_file()):
        result['eta']=estimate(root/'runs'/name,root)
    return result


def duration(seconds):
    if seconds is None:
        return 'n/a'
    seconds = max(0, int(seconds))
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return (f'{days}d ' if days else '')+f'{hours:02d}:{minutes:02d}:{seconds:02d}'


def render(result):
    state = result['status']
    eta = result['eta']
    lines = [
        f"OrcaTCA | {result['suite'] or 'setup'} | {state.get('status', result['setup_status'] or 'not_started')} | {state.get('stage', '-')}"
    ]
    if not result['active'] and not any(r['active'] for r in result['stages'].values()):
        lines.append('Supervisor inactive (use --resume-setup or start --resume to continue).')
    for role,row in result['stages'].items():
        if row['active']:
            counts=f" {row['done']}/{row['total']}" if row.get('total') is not None else ''
            lines.append(f"{role}: {row['event']}{counts} | ETA {duration(row.get('eta_seconds'))} | update {row['age_seconds']:.0f}s ago")
    if eta is None:
        return '\n'.join(lines)
    lines.append(f"Fits {eta['completed_fits']}/{eta['expected_fits']} | active {eta['active_fits']} | committed epochs {eta['committed_epochs']}/{eta['maximum_total_epochs']} (maximum budget) | holdout {eta['holdout_completed']}/{eta['expected_fits']}")
    for f in eta.get('fits',[]):
        if not f['active']:
            continue
        h = f['progress']
        n = h.get('batches', 0)
        b = h.get('batch', 0)
        rate = h.get('windows_per_second')
        age = f['heartbeat_age_seconds']
        batch=f'{b}/{n} ({100*b/n:.1f}%)' if n else '-'
        speed=f'{rate:.1f} win/s' if rate else '-'
        lines.append(f"fold{f['fold']:02d}/{f['method']}_s{f['seed']} | GPU {h.get('physical_gpu') if h.get('physical_gpu') is not None else h.get('gpu','-')} | {h['stage']} | epoch {h['epoch']+1} | batch {batch} | {speed} | {age:.0f}s ago" + (' [stale]' if age>90 else ''))
    h=eta.get('remaining_hours')
    lines.append(f"Training ETA (max epochs): {duration(h*3600 if h is not None else None)} | {eta['status']} | measured epochs {eta['measured_epochs']}")
    if eta.get('estimated_training_finish_utc'):
        lines.append('Estimated training finish (UTC): '+eta['estimated_training_finish_utc'])
    for row in eta.get('hypothetical_early_stop_scenarios',[]):
        if row['assumed_total_epochs_for_future_fits'] in (25,35):
            lines.append(f"  {row['assumed_total_epochs_for_future_fits']} epoch scenario: {duration(row['remaining_hours']*3600)}")
    cal=eta.get('estimated_calibration_hours')
    if cal is not None:
        lines.append(f"Additional calibration estimate: {duration(cal*3600)}")
    lines.append(eta['scope'])
    return '\n'.join(lines)


def monitor(root, watch=False, interval=10, as_json=False):
    if interval<1:
        raise ValueError('Interval must be at least 1 second')
    while True:
        result=snapshot(root)
        if watch and not as_json:
            print('\033[2J\033[H',end='')
        print(json.dumps(result,indent=2) if as_json else render(result),flush=True)
        if not watch:
            return
        time.sleep(interval)
