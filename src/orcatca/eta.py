"""Measured per-fold scheduling scenarios; no early-stopping prediction."""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import time
from datetime import datetime, timezone, timedelta
from .utils import process_identity

import yaml


def schedule_hours(costs, slots, active_costs=()):
    if slots < 1:
        raise ValueError('At least one execution slot is required')
    lanes = [0.0] * slots
    for i, cost in enumerate(active_costs):
        if i >= slots:
            raise ValueError("More active fits than slots")
        lanes[i] = max(0.0, float(cost))
    for cost in costs:
        lane = min(range(slots), key=lambda i: lanes[i])
        lanes[lane] += max(0.0, float(cost))
    return max(lanes, default=0) / 3600


def _read(path, default):
    return json.loads(path.read_text()) if path.is_file() else default


def estimate(run, root=None):
    run = Path(run).resolve()
    root = Path(root).resolve() if root else run.parent.parent
    config = run/'config.yaml'
    if not config.is_file():
        config = root/'configs/gpu_run.yaml'
    cfg = yaml.safe_load(config.read_text())
    exp, rt = cfg['experiment'], cfg['runtime']
    slots = (len(rt['gpu_ids']) * rt['gpu_jobs_per_device']
             if rt['device'] == 'cuda' else rt.get('cpu_jobs', 1))
    protocol = _read(root / 'state/protocol/complete.json', {})
    counts = {}
    for f in protocol.get('folds', []):
        support = f.get('support', {})
        counts[f['index']] = {
            role: sum(support.get(role, {}).get('windows', {}).values())
            for role in ('train', 'select')}
    fits = []
    measured = []
    live_rates = []
    now = time.time()
    job = _read(root/'state/job.json', {})
    live_suite = bool(job.get('suite_name') == run.name and job.get('pid') and job.get('process')
                      and process_identity(job['pid']) == job['process'])
    plan = _read(root/'gpu_plan.json', {})
    benchmark_rate = plan.get('recommended', {}).get('aggregate_windows_per_second', 0)
    if not isinstance(benchmark_rate,(int,float)) or benchmark_rate<=0:
        benchmark_rate = 0
    for fold in range(exp['folds']):
        for method in exp['methods']:
            for seed in exp['seeds']:
                path = run / f'fold{fold:02d}' / f'{method}_s{seed}'
                status = _read(path / 'status.json', {})
                epochs = [_read(p, {}) for p in sorted(path.glob('epoch_*.json'))]
                receipt = _read(path/'last.receipt.json', {})
                committed = status.get('checkpoint_epoch', -1)
                if receipt and (path/'last.pt').is_file():
                    committed = int(receipt.get('epoch',committed))
                if 'checkpoint_epoch' in status or receipt:
                    epochs = [e for e in epochs if e.get('epoch', -1) <= committed]
                times = []
                for e in epochs:
                    train = e.get('seconds', 0)
                    select = e.get('selection_seconds', 0)
                    total = e.get('epoch_wall_seconds', e.get('train_plus_selection_seconds', train + select))
                    if total > 0 and train > 0:
                        record = dict(fold=fold, method=method, train=train,
                                      select=select, total=total)
                        measured.append(record)
                        times.append(record)
                completed_epochs = max(committed+1, max((e.get('epoch', -1) + 1 for e in epochs), default=0))
                heartbeat = _read(path/'progress.json', {})
                active = bool(live_suite and heartbeat.get('pid') and heartbeat.get('process')
                              and process_identity(heartbeat['pid']) == heartbeat['process']
                              and heartbeat['process']['pgid']==job['process']['pgid']
                              and status.get('status') != 'completed')
                age = max(0, now-heartbeat.get('updated', now)) if heartbeat else None
                if active and age is not None and age <= 90 and heartbeat.get('stage') == 'training':
                    n = heartbeat.get('batches',0)
                    b = heartbeat.get('batch',0)
                    t = heartbeat.get('elapsed_seconds',0)
                    if n>0 and b>=min(10,n) and t>0:
                        live_rates.append(dict(fold=fold, method=method, train=t*n/b))
                cal = _read(path/'calibration.json', {}) if status.get('status')=='completed' else {}
                fits.append(dict(fold=fold, method=method, seed=seed,
                                 epochs=completed_epochs,
                                 completed=status.get('status') == 'completed',
                                 bad_epochs=epochs[-1].get('bad_epochs',0) if epochs else status.get('bad',0),
                                 measurements=times[-5:], active=active,
                                 progress=heartbeat if active else None, heartbeat_age_seconds=age if active else None,
                                 calibration_seconds=cal.get('elapsed_seconds'),
                                 holdout_completed=(path/'holdout.json').is_file()))
    result = dict(format='orcatca-eta/3', device=rt['device'], slots=slots,
                  expected_fits=len(fits), completed_fits=sum(f['completed'] for f in fits),
                  measured_epochs=len(measured), benchmark_windows_per_second=benchmark_rate or None,
                  active_fits=sum(f['active'] for f in fits), live_suite=live_suite,
                  generated_at=datetime.now(timezone.utc).isoformat(),
                  committed_epochs=sum(f['epochs'] for f in fits),
                  maximum_total_epochs=len(fits)*exp['epochs'],
                  holdout_completed=sum(f['holdout_completed'] for f in fits),
                  scope='Training, source selection and recorded epoch-commit overhead; excludes preparation, final calibration, '
                        'holdout evaluation, exports, downtime and future contention. '
                        'Early-stop scenarios are assumptions, not forecasts.')
    if not measured and not (benchmark_rate and counts) and not live_rates:
        for fit in fits:
            fit.pop('measurements')
        return dict(result, status='waiting_for_measurement', remaining_hours=None, fits=fits)
    if not measured:
        result['scope'] += ' Initial estimate excludes unmeasured source selection; training timing only.'
    costs = []
    extrapolated = []
    for fit in fits:
        pool = fit['measurements']
        if not pool:
            pool = [m for m in measured if (m['fold'], m['method']) == (fit['fold'], fit['method'])]
        if not pool:
            pool = [m for m in measured if m['fold'] == fit['fold']]
        if pool:
            seconds = statistics.median(m['total'] for m in pool[-15:])
            training_seconds = statistics.median(m['train'] for m in pool[-15:])
            basis = 'measured_fold'
        else:
            train_n = counts.get(fit['fold'], {}).get('train', 0)
            select_n = counts.get(fit['fold'], {}).get('select', 0)
            rates = [(m['train'] / counts[m['fold']]['train'],
                      m['select'] / max(1, counts[m['fold']]['select']), max(0.,m['total']-m['train']-m['select']))
                     for m in measured if counts.get(m['fold'], {}).get('train', 0)]
            if train_n and rates:
                training_seconds = train_n * statistics.median(x[0] for x in rates)
                seconds = training_seconds + select_n * statistics.median(x[1] for x in rates) + statistics.median(x[2] for x in rates)
                basis = 'scaled_by_train_and_selection_window_counts'
            elif measured:
                seconds = statistics.median(m['total'] for m in measured)
                training_seconds = statistics.median(m['train'] for m in measured)
                basis = 'unscaled_fallback_missing_protocol_counts'
            else:
                same = [m['train'] for m in live_rates if m['fold']==fit['fold']]
                scaled = [m['train']/counts[m['fold']]['train']*train_n for m in live_rates
                          if train_n and counts.get(m['fold'],{}).get('train')]
                if same:
                    seconds = statistics.median(same)
                    basis = 'live_training_only'
                elif scaled:
                    seconds = statistics.median(scaled)
                    basis = 'scaled_live_training_only'
                elif benchmark_rate and train_n:
                    seconds = train_n * slots / benchmark_rate
                    basis = 'benchmark_training_only'
                elif live_rates:
                    seconds = statistics.median(m['train'] for m in live_rates)
                    basis = 'unscaled_live_training_only'
                else:
                    seconds = max(c['train'] for c in counts.values()) * slots / benchmark_rate
                    basis = 'benchmark_fallback_max_fold_training_only'
                training_seconds = seconds
            extrapolated.append(f"fold{fit['fold']:02d}/{fit['method']}_s{fit['seed']}")
        fit['estimated_epoch_seconds'] = seconds
        fit['estimated_training_seconds'] = training_seconds
        heartbeat = fit['progress'] or {}
        credit = 0.
        if fit['active'] and fit['heartbeat_age_seconds'] <= 90 and heartbeat.get('epoch') == fit['epochs']:
            batch, batches = heartbeat.get('batch',0), heartbeat.get('batches',0)
            fraction = min(1., max(0.,batch/batches)) if batches else 0.
            if heartbeat.get('stage') == 'training':
                credit = fraction * training_seconds
            elif heartbeat.get('stage') == 'selection':
                credit = training_seconds + fraction * max(0., seconds-training_seconds)
        fit['live_epoch_credit_seconds'] = credit
        fit['timing_basis'] = basis
        fit.pop('measurements')
        costs.append(0 if fit['completed'] or fit['bad_epochs']>=exp['patience'] else max(0, max(0, exp['epochs'] - fit['epochs']) * seconds-credit))
    def scheduled(work):
        active = [w for f,w in zip(fits,work) if f['active'] and not f['completed']]
        pending = [w for f,w in zip(fits,work) if not f['active'] and not f['completed']]
        if len(active)>slots:
            return schedule_hours(work, slots)
        return schedule_hours(pending, slots, active)
    remaining = scheduled(costs)
    result.update(status=('initial_training_only' if not measured else 'partial_measurement' if extrapolated else 'measured_all_folds'),
                  remaining_hours=remaining,
                  estimated_training_finish_utc=(datetime.now(timezone.utc)+timedelta(hours=remaining)).isoformat() if live_suite else None,
                  ideal_division_hours=sum(costs) / slots / 3600,
                  maximum_epochs=exp['epochs'], extrapolated_fits=extrapolated,
                  fits=fits)
    scenarios = []
    for target in (20, 25, 30, 35, 40):
        if target >= exp['epochs']:
            continue
        work = []
        for f in fits:
            # Patience bounds the number of bad epochs remaining.
            earliest = min(exp['epochs'], f['epochs'] + max(0, exp['patience'] - f['bad_epochs']))
            assumed = min(exp['epochs'], max(target, earliest))
            work.append(0 if f['completed'] or f['bad_epochs']>=exp['patience'] else max(0, max(0, assumed - f['epochs']) * f['estimated_epoch_seconds']-f['live_epoch_credit_seconds']))
        scenarios.append(dict(assumed_total_epochs_for_future_fits=target,
                              remaining_hours=scheduled(work)))
    result['hypothetical_early_stop_scenarios'] = scenarios
    completed_cal = [f['calibration_seconds'] for f in fits if f['calibration_seconds'] is not None]
    result['estimated_calibration_hours'] = ((len(fits)-result['completed_fits'])*statistics.median(completed_cal)/slots/3600
                                            if completed_cal else None)
    result['calibration_timing_samples'] = len(completed_cal)
    return result
