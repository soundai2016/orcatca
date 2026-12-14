"""Source-only, paired-view CUDA tuning with numerical and memory gates."""
from __future__ import annotations

import argparse
import copy
import itertools
import math
import os
from pathlib import Path
import subprocess
import statistics
import sys
import time

from .utils import atomic_json, code_digest, digest, read_json
from .gpu_schedule import child_environment, device_tokens


def inspect_devices(gpu_ids):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use a CUDA PyTorch environment; CPU fallback is disabled.')
    if len(set(gpu_ids)) != len(gpu_ids) or not gpu_ids:
        raise ValueError('GPU IDs must be nonempty and distinct')
    if any(type(i) is not int or i < 0 or i >= torch.cuda.device_count() for i in gpu_ids):
        raise ValueError(f'Requested devices {gpu_ids}; only {torch.cuda.device_count()} CUDA devices visible')
    rows = []
    from .devices import active_binding, canonical_uuid, canonical_name
    binding=active_binding()
    mask=[x.strip() for x in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if x.strip()]
    bound={r['uuid']:r for r in binding['devices']} if binding else {}
    for i in gpu_ids:
        p = torch.cuda.get_device_properties(i)
        entry=dict(visible_ordinal=i, name=p.name, capability=[p.major, p.minor],
                         total_memory_bytes=p.total_memory,
                         uuid=str(getattr(p, 'uuid', 'unavailable')))
        if binding:
            if i>=len(mask) or mask[i] not in bound:
                raise ValueError('Visible CUDA devices differ from the frozen physical UUID binding')
            expected=bound[mask[i]]
            if entry['uuid']!='unavailable' and canonical_uuid(entry['uuid'])!=canonical_uuid(expected['uuid']):
                raise ValueError('CUDA returned a device outside the selected physical binding')
            if canonical_name(entry['name'])!=canonical_name(expected['name']):
                raise ValueError('CUDA/NVIDIA device names disagree for the selected UUID')
            entry['uuid_verification']='torch_uuid_matches_physical_binding' if entry['uuid']!='unavailable' else 'selected_uuid_visibility_mask_only'
            entry.update(uuid=expected['uuid'],physical_index=expected['physical_index'],
                         pci_bus_id=expected['pci_bus_id'],reported_memory_mib=expected['memory_total_mib'])
        free, total = torch.cuda.mem_get_info(i)
        entry['available_memory_bytes']=free
        rows.append(entry)
    if len({(r['name'], tuple(r['capability']), r['total_memory_bytes']) for r in rows}) != 1:
        raise ValueError('Use GPUs with the same model, capability and memory for one frozen suite')
    return dict(torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), devices=rows,
                mask=os.environ.get('CUDA_VISIBLE_DEVICES'),physical_binding=binding)


def _source_identity(root, cfg):
    from .train import protocol_inputs
    from .utils import sha256
    protocol, manifest, rows, records, cache, cache_hash = protocol_inputs(root, cfg, 0)
    return dict(fold=0, protocol_identity=protocol['identity'],
                manifest_sha256=sha256(manifest), cache_sha256=cache_hash,
                training_ids_sha256=digest([r['id'] for r in rows if r['split']=='train']))


def validate_plan(root, cfg, selected, gpu_ids):
    """A saved benchmark is reusable only with the same code, data and backend."""
    if selected.get('format') != 'orcatca-gpu-plan/2':
        raise ValueError('Unsupported GPU plan')
    if selected.get('code_sha256') != code_digest(root) or selected.get('config_sha256') != digest(cfg):
        raise ValueError('GPU plan code/configuration changed')
    from .devices import bind_runtime
    bind_runtime(cfg.get('runtime',{}))
    current = inspect_devices(gpu_ids)
    prior = selected['hardware']
    for key in ('torch','cuda','cudnn'):
        if current[key] != prior[key]:
            raise ValueError('GPU plan runtime changed: ' + key)
    fields=('name','capability','total_memory_bytes','visible_ordinal')
    if cfg.get('runtime',{}).get('device_binding'):
        fields+=('uuid','physical_index','pci_bus_id')
    old=[{k:d[k] for k in fields} for d in prior['devices']]
    new=[{k:d[k] for k in fields} for d in current['devices']]
    if new != old:
        raise ValueError('GPU plan hardware changed')
    if selected.get('input_identity') != _source_identity(root,cfg):
        raise ValueError('GPU plan source protocol/cache changed')
    return current


def choose_confirmed(candidates):
    eligible=[c for c in candidates if c.get('confirmation_status')=='passed']
    if not eligible:
        raise RuntimeError('No GPU plan passed repeated confirmation')
    return max(eligible,key=lambda c:c['confirmed_median_windows_per_second'])


def _source_loader(root, cfg, rt, seed=6741):
    from .train import protocol_inputs, loader
    from .dataset import AudioDataset
    from .objective import training_weights
    from .config import METHODS
    protocol, manifest, rows, records, cache, cache_hash = protocol_inputs(root, cfg, 0)
    rows = [r for r in rows if r['split'] == 'train']
    if not rows:
        raise ValueError('No source-training windows for tuning')
    method = 'natural_subtype_mixstyle'
    strength = cfg['experiment']['balance_strength'] if METHODS[method]['balance'] else 0
    weights, _ = training_weights(rows, strength, cfg['experiment']['max_weight'])
    dataset = AudioDataset(root, rows, records, cfg, weights, cache)
    batches = loader(dataset, cfg, rt, True, seed)
    batches.sampler.set_epoch(5)
    return batches, dict(fold=0, role='train', windows=len(rows),
                         protocol_identity=protocol['identity'], cache_sha256=cache_hash,
                         tuning_uses_holdout=False, tuning_uses_labels_for_ranking=False)


def _update(model, ema, optimizer, rt, cfg, batch_iter, update_index,
            method='natural_subtype_mixstyle',seed=6741):
    """A full effective-batch update with the production augmentation/objective."""
    import torch
    from .config import METHODS
    from .objective import loss_per_sample
    from .tail import negative_tail
    from .transforms import transform
    from .train import update_ema
    settings = cfg['experiment']
    micro, effective = settings['batch_size'], settings['global_batch']
    accumulate = effective // micro
    recipe = METHODS[method]
    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device=rt.device)
    count_total = 0
    probe = None
    for index in range(accumulate):
        batch = next(batch_iter)
        x, y, subtype, weight, site, rec, _ = batch
        count = len(y)
        if count != micro:
            raise ValueError('Benchmark requires full microbatches; source subset is too small')
        y_host, subtype_host = y.numpy(), subtype.numpy()
        x = x.to(rt.device, non_blocking=rt.cfg.get('pin_memory', False))
        y = y.to(rt.device, non_blocking=rt.cfg.get('pin_memory', False))
        subtype = subtype.to(rt.device, non_blocking=rt.cfg.get('pin_memory', False))
        weight = weight.to(rt.device, non_blocking=rt.cfg.get('pin_memory', False))
        step = update_index * accumulate + index
        augmented, _ = transform(x, recipe['transform'], cfg['augmentation'],
                                 site.numpy(), rec.numpy(), seed, 5, step)
        with rt.autocast():
            logits = model(rt.prepare_input(torch.cat((x, augmented), 0)))
        loss, _, _, _ = loss_per_sample(logits[:count], logits[count:], y, subtype,
                                        settings, recipe, 5)
        tail, _ = negative_tail(logits[:count], logits[count:], y_host, subtype_host,
                                rec.numpy(), settings, recipe.get('tail'), seed, 5, step)
        value = ((loss * weight).sum() + count * tail) / effective
        value.backward()
        total_loss += value.detach()
        count_total += count
        probe = x
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
    optimizer.step()
    update_ema(ema, model, settings['ema_decay'])
    return count_total, total_loss, probe


def _models(rt, cfg,seed=6741):
    import torch
    from .model import AcousticNet
    rt.seed(seed)
    e = cfg['experiment']
    model = rt.prepare_model(AcousticNet(e['width'], e['dropout']))
    model.train()
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=e['learning_rate'],
                                 weight_decay=e['weight_decay'])
    return model, ema, optimizer


def source_trajectory_gate(rt, cfg, batches, updates=3):
    """Compare identical source updates against FP32."""
    import torch
    if rt.cfg['precision'] == 'fp32':
        return dict(status='passed', reference='fp32', candidate='fp32',
                    scope='Identical precision; synthetic layout gate still applies')
    count = updates * cfg['experiment']['global_batch'] // cfg['experiment']['batch_size']
    fixed = list(itertools.islice(iter(batches), count))
    if len(fixed) != count:
        raise ValueError('Insufficient source windows for trajectory gate')
    outputs = []
    for precision in ('fp32', rt.cfg['precision']):
        with rt.precision_mode(precision):
            model, ema, optimizer = _models(rt, cfg)
            initial = torch.cat([p.detach().flatten().cpu() for p in model.parameters()])
            iterator = iter(fixed)
            losses = []
            for step in range(updates):
                _, loss, probe = _update(model, ema, optimizer, rt, cfg, iterator, step)
                losses.append(float(loss))
            model.eval()
            with torch.no_grad(), rt.autocast():
                logits = model(rt.prepare_input(probe)).float().cpu()
            weights = torch.cat([p.detach().flatten().cpu() for p in model.parameters()])
            outputs.append(dict(logits=logits, weights=weights, delta=weights-initial,
                                losses=torch.tensor(losses)))
            del model, ema, optimizer, weights, initial, logits, probe, loss
            torch.cuda.empty_cache()
    ref, test = outputs
    measurements = {}
    for key in ('logits', 'weights', 'delta', 'losses'):
        a, b = ref[key].float(), test[key].float()
        measurements[key + '_relative_l2'] = float(torch.linalg.vector_norm(a-b) /
                                                    torch.linalg.vector_norm(a).clamp_min(1e-12))
    limits = dict(logits_relative_l2=.03, weights_relative_l2=.003,
                  delta_relative_l2=.15, losses_relative_l2=.02)
    passed = all(math.isfinite(measurements[k]) and measurements[k] <= v
                 for k, v in limits.items())
    return dict(status='passed' if passed else 'failed', updates=updates,
                source_windows=updates*cfg['experiment']['global_batch'],
                measurements=measurements, limits=limits,
                objective='natural_subtype_mixstyle',
                scope='Same source examples and random streams for three fine-auxiliary AdamW updates. '
                      'This is a numerical screen, not full-training accuracy equivalence.')


def worker(config, root, output, mode, ready=None, go=None,
           updates=12, warmup=2, timeout=1200):
    # Terminate the worker group if the coordinator exits unexpectedly.
    if sys.platform == 'linux':
        import ctypes
        import signal
        expected_parent = int(os.getenv('ORCATCA_PARENT_PID', str(os.getppid())))
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), 'Cannot supervise benchmark worker lifetime')
        if expected_parent == 1 or os.getppid() != expected_parent:
            raise RuntimeError('Benchmark coordinator exited during worker launch')
    import torch
    from .config import load
    from .runtime import Runtime
    from .train import close_loader
    from .gpu_precision import check_precision
    cfg = load(config)
    rt = None
    batches = None
    try:
        if updates < 1 or warmup < 1:
            raise ValueError('Benchmark update counts must be positive')
        rt = Runtime(cfg['runtime'])
        if rt.kind != 'cuda':
            raise ValueError('GPU benchmark requires CUDA')
        slot=int(os.getenv('ORCATCA_GPU_SLOT','0'))
        seeds=cfg['experiment']['seeds']
        seed=6741 if mode=='gate' else seeds[slot % len(seeds)] + 1009*(slot//len(seeds))
        batches, source = _source_loader(Path(root), cfg, rt,seed)
        if mode == 'gate':
            sample = next(iter(batches))[0]
            shape = tuple(sample.shape)
            gate = check_precision(rt, shape, cfg['experiment']['width'],
                                   experiment=cfg['experiment'])
            trajectory = source_trajectory_gate(rt, cfg, batches) if gate['status']=='passed' else None
            result = dict(status='passed' if gate['status']=='passed' and trajectory and
                          trajectory['status']=='passed' else 'failed', numerical=gate,
                          source_trajectory=trajectory, source=source)
        else:
            model, ema, optimizer = _models(rt, cfg,seed)
            def iterator():
                while True:
                    for batch in batches:
                        if len(batch[1]) == cfg['experiment']['batch_size']:
                            yield batch
            stream = iterator()
            methods = cfg['experiment']['methods']
            for i in range(warmup):
                _update(model, ema, optimizer, rt, cfg, stream, i,
                        methods[(i+slot) % len(methods)],seed)
            rt.sync()
            atomic_json(Path(ready), dict(ready=True, pid=os.getpid()))
            deadline = time.monotonic() + timeout
            while not Path(go).is_file():
                if time.monotonic() > deadline:
                    raise TimeoutError('Benchmark start barrier timed out')
                time.sleep(.02)
            torch.cuda.reset_peak_memory_stats()
            rt.sync()
            started = time.monotonic()
            windows = 0
            finite = True
            for i in range(updates):
                n, loss, _ = _update(model, ema, optimizer, rt, cfg, stream, warmup+i,
                                     methods[(i+slot) % len(methods)],seed)
                windows += n
                finite = finite and bool(torch.isfinite(loss))
            rt.sync()
            ended = time.monotonic()
            result = dict(status='passed' if finite else 'failed', windows=windows,
                          elapsed_seconds=ended-started, start_monotonic=started,
                          end_monotonic=ended, windows_per_second=windows/(ended-started),
                          max_allocated_bytes=torch.cuda.max_memory_allocated(),
                          max_reserved_bytes=torch.cuda.max_memory_reserved(), source=source,
                          updates=updates, warmup_updates=warmup,
                          throughput_seed=seed,
                          precision=cfg['runtime']['precision'],
                          scope='Real source-training windows with two views, augmentation, '
                                'all requested objectives, backward, accumulation, clipping, '
                                'AdamW and EMA. Excludes epoch selection/evaluation/export.')
        atomic_json(Path(output), result)
        return 0 if result['status']=='passed' else 2
    except BaseException as exc:
        atomic_json(Path(output), dict(status='failed', error=type(exc).__name__, message=str(exc)))
        return 2
    finally:
        close_loader(batches)
        if rt:
            rt.close()


def _launch_workers(root, cfg_paths, device_list, out, mode, threads, updates, warmup, timeout, lock_fd=None):
    tokens = device_tokens(device_list)
    children, logs = [], []
    go = out / 'go.json'
    results = []
    try:
        for slot, (config, token) in enumerate(zip(cfg_paths, tokens)):
            result = out / f'worker{slot}.json'
            ready = out / f'ready{slot}.json'
            log = (out / f'worker{slot}.log').open('wb')
            logs.append(log)
            cmd = [sys.executable, '-m', 'orcatca.gpu_benchmark', '--worker',
                   '--config', str(config), '--root', str(root), '--out', str(result),
                   '--mode', mode, '--ready', str(ready), '--go', str(go),
                   '--updates', str(updates), '--warmup', str(warmup), '--timeout', str(timeout)]
            env=child_environment(token, threads, slot)
            env['ORCATCA_PARENT_PID']=str(os.getpid())
            kwargs=dict(cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            if lock_fd is not None:
                kwargs['pass_fds']=(lock_fd,)
            child = subprocess.Popen(cmd, **kwargs)
            children.append((child, result, ready))
        deadline = time.monotonic() + timeout
        while any(c.poll() is None for c, _, _ in children):
            if mode == 'throughput' and not go.exists() and all(p.is_file() for _, _, p in children):
                atomic_json(go, dict(start=True))
            failed = any(c.poll() not in (None, 0) for c, _, _ in children)
            if failed or time.monotonic() > deadline:
                break
            time.sleep(.05)
        for c, path, _ in children:
            if path.is_file():
                results.append(read_json(path))
            else:
                results.append(dict(status='failed', message='Worker failed or exceeded benchmark timeout'))
        return results
    finally:
        import signal
        for child, _, _ in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        deadline = time.monotonic()+10
        for child, _, _ in children:
            try:
                child.wait(timeout=max(.1, deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        for log in logs:
            log.close()


def plan(root, config, out, gpu_ids, jobs=(1,2), workers=(2,4),
         precisions=('fp32','tf32','bf16'), updates=12, warmup=2, timeout=1200, lock_fd=None,
         physical_gpus=None,profile=None,resume=False):
    import yaml
    from .config import load, validate
    root, out = Path(root).resolve(), Path(out).resolve()
    if out.exists() and not resume:
        raise FileExistsError('Use a new benchmark output directory or --resume')
    cfg = load(config)
    if cfg['runtime']['device'] != 'cuda' or cfg['runtime']['nproc'] != 1:
        raise ValueError('Independent CUDA configuration required')
    from .devices import prepare_runtime
    prepare_runtime(cfg['runtime'],physical_gpus,profile)
    gpu_ids=cfg['runtime']['gpu_ids']
    if any(type(j) is not int or j < 1 for j in jobs) or any(type(w) is not int or w < 0 for w in workers):
        raise ValueError('Invalid concurrency or DataLoader workers')
    hardware = inspect_devices(gpu_ids)
    input_identity = _source_identity(root,cfg)
    request = dict(format='orcatca-gpu-plan/2', code_sha256=code_digest(root), config_sha256=digest(cfg),
                   hardware=hardware, input_identity=input_identity, jobs=list(jobs), workers=list(workers),
                   precisions=list(precisions), updates=updates, warmup=warmup, timeout=timeout)
    if out.exists() and not (out/'request.json').exists():
        if any(out.iterdir()):
            raise ValueError('Incomplete benchmark request with unknown files; preserve it')
        out.rmdir()
    if out.exists():
        prior = read_json(out/'request.json')
        validate_plan(root,cfg,prior,gpu_ids)
        for key in ('jobs','workers','precisions','updates','warmup','timeout'):
            if prior[key] != request[key]:
                raise ValueError('Benchmark request changed: ' + key)
        if (out/'gpu_plan.json').exists():
            result = read_json(out/'gpu_plan.json')
            validate_plan(root,cfg,result,gpu_ids)
            return result
    else:
        out.mkdir(parents=True)
        atomic_json(out/'request.json', request)
        (out/'input_config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
        atomic_json(out/'hardware.json', hardware)
    def trial_directory(path, receipt):
        if (path/receipt).is_file():
            return read_json(path/receipt)
        if path.exists():
            path.rename(path.with_name(path.name + '_interrupted_' + str(time.time_ns())))
        path.mkdir()
        return None
    from .logging import event
    started = time.monotonic()
    valid_precision = []
    gates = {}
    for gate_index, precision in enumerate(precisions):
        base = copy.deepcopy(cfg)
        base['runtime'].update(precision=precision, gpu_ids=gpu_ids,
                               gpu_jobs_per_device=1, workers=0)
        validate(base)
        path = out / ('gate_' + precision)
        saved_gate = trial_directory(path, 'gate.json')
        config_path = path/'config.yaml'
        event('benchmark_gate_progress', completed=gate_index,total=len(precisions), precision=precision)
        if saved_gate is None:
            config_path.write_text(yaml.safe_dump(base, sort_keys=False))
            rows = _launch_workers(root, [config_path]*len(gpu_ids), gpu_ids, path,
                                   'gate', base['runtime']['threads'], updates, warmup, timeout, lock_fd)
            atomic_json(path/'gate.json', dict(precision=precision, workers=rows))
        else:
            rows = saved_gate['workers']
        gates[precision] = rows
        if all(r['status']=='passed' for r in rows):
            valid_precision.append(precision)
    if 'fp32' not in valid_precision:
        raise RuntimeError('Strict FP32 reference failed; inspect gate logs before training')
    candidates = []
    for precision, count, num_workers in itertools.product(valid_precision, jobs, workers):
        base = copy.deepcopy(cfg)
        base['runtime'].update(precision=precision, gpu_ids=gpu_ids,
                               gpu_jobs_per_device=count, workers=num_workers)
        validate(base)
        name = f'{precision}_jobs{count}_workers{num_workers}'
        path = out/name
        saved_candidate = trial_directory(path, 'candidate.json')
        config_path = path/'config.yaml'
        assigned = gpu_ids * count
        event('benchmark_candidate_progress', completed=len(candidates), total=len(valid_precision)*len(jobs)*len(workers), candidate=name, elapsed_seconds=time.monotonic()-started)
        if saved_candidate is not None:
            candidates.append(saved_candidate)
            continue
        config_path.write_text(yaml.safe_dump(base, sort_keys=False))
        # Concurrent workers can share the same visible GPU.
        rows = _launch_repeated(root, config_path, assigned, path, base, updates, warmup, timeout,lock_fd)
        passed = all(r['status']=='passed' for r in rows)
        candidate = dict(name=name, precision=precision, jobs_per_device=count,
                         workers=num_workers, measurements=rows, status='failed')
        if passed:
            peak_per_device = [sum(r['max_reserved_bytes'] for r, device in zip(rows,assigned) if device==g)
                               for g in gpu_ids]
            within_memory = all(peak < .9*h['available_memory_bytes']
                                for peak,h in zip(peak_per_device,hardware['devices']))
            elapsed = max(r['end_monotonic'] for r in rows)-min(r['start_monotonic'] for r in rows)
            candidate.update(status='passed' if within_memory else 'memory_margin_failed',
                             aggregate_windows_per_second=sum(r['windows'] for r in rows)/elapsed,
                             peak_reserved_bytes_per_device=peak_per_device)
        atomic_json(path/'candidate.json', candidate)
        candidates.append(candidate)
        atomic_json(out/'measurements.json', dict(gates=gates,candidates=candidates))
    valid = [c for c in candidates if c['status']=='passed']
    if not valid:
        raise RuntimeError('No concurrent GPU plan passed; inspect measurements and worker logs')
    # Rank each finalist by the median of three independent trials.
    finalists = sorted(valid,key=lambda c:c['aggregate_windows_per_second'],reverse=True)[:2]
    for finalist_index, candidate in enumerate(finalists):
        values=[candidate['aggregate_windows_per_second']]
        confirmations=[]
        for trial in range(2):
            base=copy.deepcopy(cfg)
            base['runtime'].update(precision=candidate['precision'],gpu_ids=gpu_ids,
                gpu_jobs_per_device=candidate['jobs_per_device'],workers=candidate['workers'])
            path=out/(candidate['name']+f'_confirm{trial+1}')
            saved_confirmation = trial_directory(path, 'confirmation.json')
            event('benchmark_confirmation_progress',completed=finalist_index*2+trial,total=len(finalists)*2,candidate=candidate['name'])
            if saved_confirmation is not None:
                confirmations.append(saved_confirmation)
                if saved_confirmation['status']=='passed':
                    values.append(saved_confirmation['aggregate_windows_per_second'])
                continue
            config_path = path / 'config.yaml'
            config_path.write_text(yaml.safe_dump(base, sort_keys=False))
            assigned=gpu_ids*candidate['jobs_per_device']
            rows=_launch_repeated(root,config_path,assigned,path,base,updates,warmup,timeout,lock_fd)
            confirmation=dict(measurements=rows,status='failed')
            if all(r['status']=='passed' for r in rows):
                peaks=[sum(r['max_reserved_bytes'] for r,g in zip(rows,assigned) if g==device) for device in gpu_ids]
                elapsed=max(r['end_monotonic'] for r in rows)-min(r['start_monotonic'] for r in rows)
                speed=sum(r['windows'] for r in rows)/elapsed
                if all(peak < .9*h['available_memory_bytes'] for peak,h in zip(peaks,hardware['devices'])):
                    confirmation.update(status='passed',aggregate_windows_per_second=speed)
                    values.append(speed)
            atomic_json(path/'confirmation.json', confirmation)
            confirmations.append(confirmation)
        candidate.update(confirmations=confirmations,
                         confirmation_status='passed' if len(values)==3 else 'failed')
        if len(values)==3:
            candidate.update(confirmed_median_windows_per_second=statistics.median(values),
                trial_windows_per_second=values,
                relative_trial_range=(max(values)-min(values))/statistics.median(values))
    atomic_json(out/'measurements.json',dict(gates=gates,candidates=candidates))
    best=choose_confirmed(candidates)
    recommended = dict(precision=best['precision'],gpu_ids=gpu_ids,
                       gpu_jobs_per_device=best['jobs_per_device'], workers=best['workers'],
                       threads=cfg['runtime']['threads'],memory_format=cfg['runtime']['memory_format'],
                       pin_memory=cfg['runtime'].get('pin_memory', True),
                       prefetch_factor=cfg['runtime'].get('prefetch_factor',2),
                       deterministic=cfg['runtime'].get('deterministic',True),
                       aggregate_windows_per_second=best['confirmed_median_windows_per_second'])
    result=dict(format='orcatca-gpu-plan/2', recommended=recommended, hardware=hardware,
                config_sha256=digest(cfg), code_sha256=code_digest(root),
                input_identity=input_identity,
                gates=gates, benchmark_updates=updates, warmup_updates=warmup,
                selected_trials=best['trial_windows_per_second'],
                relative_trial_range=best['relative_trial_range'],
                views_per_window=2, batch_size=cfg['experiment']['batch_size'],
                global_batch=cfg['experiment']['global_batch'],
                scope='Source-only tuning; no holdout labels, predictions or performance used. '
                      'Numerical gates do not establish identical final accuracy. '
                      'Training speed excludes epoch selection and final evaluation.')
    atomic_json(out/'gpu_plan.json',result)
    event('benchmark_complete', recommended=recommended)
    return result


def _launch_repeated(root, config, assigned, path, base, updates,warmup,timeout,lock_fd=None):
    mapped = [device_tokens([i])[0] for i in assigned]
    previous = os.environ.get('CUDA_VISIBLE_DEVICES')
    try:
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(mapped)
        return _launch_workers(root,[config]*len(assigned),list(range(len(assigned))),path,
                               'throughput',base['runtime']['threads'],updates,warmup,timeout,lock_fd)
    finally:
        if previous is None:
            os.environ.pop('CUDA_VISIBLE_DEVICES',None)
        else:
            os.environ['CUDA_VISIBLE_DEVICES']=previous


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker', action='store_true')
    p.add_argument('--config', required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--mode',choices=['gate','throughput'],default='throughput')
    p.add_argument('--ready')
    p.add_argument('--go')
    p.add_argument('--updates', type=int, default=12)
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--timeout', type=int, default=1200)
    a=p.parse_args()
    if not a.worker:
        p.error('Use the public gpu-plan command')
    raise SystemExit(worker(a.config,a.root,a.out,a.mode,a.ready,a.go,a.updates,a.warmup,a.timeout))
