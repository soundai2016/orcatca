#!/usr/bin/env python3
"""Package a completed workspace without retraining or changing frozen files."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED
import yaml

ROOT = Path(__file__).resolve().parents[1]
RECORDED = 'orcatca_20261209T043226Z_1d03f29c'
EXCLUDED = {'NOTICE', 'SHA256SUMS', 'REPORT_SHA256.json'}
LABELS = {'natural_mixstyle': 'binary', 'natural_subtype_mixstyle': 'fine',
          'natural_coarse_mixstyle': 'coarse', 'natural_threeclass_mixstyle': 'three-class'}
RELEASE_FILES = ('best_models.tar.gz', 'training-results.zip', 'models.csv',
                 'README.md', 'LICENSE')
PROTECTED = ('runs', 'state', 'data', 'measured', 'analysis', 'src', 'scripts',
             'tests', 'configs', 'docs', 'assets')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def file_at(root, name):
    path = root / name
    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Missing or unsafe input: {path}')
    return path


def match(path, expected):
    if not expected:
        raise ValueError(f'Missing original receipt: {path}')
    with path.open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'Original receipt differs: {path}')


def release_target(workspace, target, overwrite):
    """Check the destination without following a symlink or touching source files."""
    path = Path(target if target is not None else workspace / 'huggingface').absolute()
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError('The release directory and its parents must not be symlinks')
    path = path.resolve()
    for root in {workspace, ROOT.resolve()}:
        protected = (root / part for part in PROTECTED)
        if any(path.is_relative_to(p.resolve()) or p.resolve().is_relative_to(path)
               for p in protected):
            raise ValueError('Choose a release directory outside source, data, runs and state')
    if path.exists() and not path.is_dir():
        raise ValueError(f'Release destination is not a directory: {path}')
    for name in RELEASE_FILES:
        item = path / name
        if item.is_symlink() or (item.exists() and not item.is_file()):
            raise ValueError(f'Unsafe release output: {item}')
        if not overwrite and item.exists():
            raise FileExistsError(f'Release file already exists (--no-overwrite): {item}')
    return path


def publish(stage, target, overwrite):
    """Replace only generated files; restore previous files if publication fails."""
    # Recheck after packaging, so a path changed during compression is not trusted.
    if any(part.is_symlink() for part in (target, *target.parents)):
        raise ValueError('The release destination changed to a symlink')
    if not target.exists():
        stage.rename(target)
        return
    if not target.is_dir():
        raise ValueError(f'Release destination is not a directory: {target}')
    for name in RELEASE_FILES:
        item = target / name
        if item.is_symlink() or (item.exists() and not item.is_file()):
            raise ValueError(f'Unsafe release output: {item}')
        if not overwrite and item.exists():
            raise FileExistsError(f'Release file already exists (--no-overwrite): {item}')
    backup = Path(tempfile.mkdtemp(prefix='.release-backup-', dir=target.parent))
    replaced = []
    keep_backup = False
    try:
        for name in RELEASE_FILES:
            previous = target / name
            if previous.exists():
                # Hard links avoid copying large archives on the same filesystem.
                try:
                    os.link(previous, backup / name, follow_symlinks=False)
                except OSError:
                    shutil.copy2(previous, backup / name)
        for name in RELEASE_FILES:
            (stage / name).replace(target / name)
            replaced.append(name)
    except BaseException as error:
        failed = []
        for name in reversed(replaced):
            try:
                if (backup / name).exists():
                    (backup / name).replace(target / name)
                else:
                    (target / name).unlink()
            except OSError:
                failed.append(name)
        if failed:
            keep_backup = True
            raise RuntimeError(
                f'Could not restore {failed}; previous files remain in {backup}'
            ) from error
        raise
    finally:
        if not keep_backup:
            shutil.rmtree(backup)


def export(workspace, name, target=None, *, overwrite=True):
    workspace = Path(workspace).resolve()
    target = release_target(workspace, target, overwrite)
    if not name or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}', name):
        raise ValueError('Supply a valid completed suite name')
    suite = workspace / 'runs' / name
    cfg = yaml.safe_load(file_at(suite, 'config.yaml').read_text())
    if read(file_at(suite, 'config.json')).get('config') != cfg or cfg['name'] != name:
        raise ValueError('Frozen configuration mismatch')
    proto = workspace / 'state/protocol'
    ref = cfg.get('input_reference')
    if ref:
        candidate = file_at(workspace, ref['protocol_complete'])
        match(candidate, ref['protocol_sha256'])
        proto = candidate.parent
    if target.is_relative_to(proto.resolve()) or proto.resolve().is_relative_to(target):
        raise ValueError('Choose a release directory outside the frozen protocol directory')
    complete = read(file_at(proto, 'complete.json'))
    for key, receipt in complete['files'].items():
        match(file_at(proto, key), receipt)
    methods, seeds = cfg['experiment']['methods'], cfg['experiment']['seeds']
    if not methods or not seeds or not cfg['experiment']['folds']:
        raise ValueError('Empty fit grid')
    fits = []
    for fold in range(cfg['experiment']['folds']):
        for method in methods:
            for seed in seeds:
                if not re.fullmatch(r'[A-Za-z0-9_-]+', method) or type(seed) is not int or seed < 0:
                    raise ValueError('Invalid fit identifier')
                key = f'fold{fold:02d}/{method}_s{seed}'
                fit = suite / key
                status, cal, held = (read(file_at(fit, f'{s}.json')) for s in ('status', 'calibration', 'holdout'))
                if status.get('status') != 'completed' or not cal.get('identity') or not status.get('identity') == cal['identity'] == held.get('identity'):
                    raise ValueError(f'Incomplete or mismatched fit: {key}')
                weight = file_at(fit, 'best.pt')
                if held.get('best_sha256') != cal['best_sha256']:
                    raise ValueError(f'Checkpoint receipt differs: {key}')
                match(weight, cal['best_sha256'])
                match(file_at(proto, complete['folds'][fold]['manifest']), held.get('manifest_sha256'))
                for file, receipt in [('select_best', cal.get('select_best_predictions_sha256')), ('calibration', cal.get('calibration_predictions_sha256')), ('holdout', held.get('predictions_sha256'))]:
                    match(file_at(fit, file + '.jsonl.gz'), receipt)
                fits.append((key, weight, fold, method, seed, cal))
    if len({x[0] for x in fits}) != len(fits):
        raise ValueError('Duplicate fit identifiers')
    # The bundled paper snapshot belongs to one recorded fit grid only.
    paper = name == RECORDED
    if paper:
        with (ROOT / 'data/fit_index.csv').open() as f:
            index = {f"{r['fold']}/{r['method']}_s{r['seed']}": (r['best_sha256'], r['identity']) for r in csv.DictReader(f)}
        if index != {key: (cal['best_sha256'], cal['identity']) for key, _, _, _, _, cal in fits}:
            raise ValueError('Recorded checkpoints do not match the paper snapshot')
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix='.release-', dir=target.parent))
    try:
        with tarfile.open(temp / 'best_models.tar.gz', 'w:gz') as archive:
            for key, weight, *_ in fits:
                archive.add(weight, arcname=key + '/best.pt', recursive=False)
        with ZipFile(temp / 'training-results.zip', 'w', ZIP_DEFLATED, allowZip64=True) as archive:
            for path in sorted(suite.rglob('*')):
                rel = path.relative_to(suite)
                if path.is_file() and not path.is_symlink() and not {'logs', 'research'}.intersection(rel.parts) and path.name not in EXCLUDED and (path.suffix in {'.json', '.csv', '.yaml', '.pdf', '.png'} or path.name.endswith(('.jsonl.gz', '.csv.gz'))):
                    archive.write(file_at(suite, rel), 'runs/' + rel.as_posix())
            for path in sorted(proto.glob('*')):
                if path.is_file() and not path.is_symlink() and path.name not in EXCLUDED and (path.suffix in {'.json', '.csv'} or path.name.endswith('.jsonl.gz')):
                    archive.write(path, 'state/protocol/' + path.name)
            archive.writestr('REPORT_INDEX.json', json.dumps({'suite': name, 'fits': len(fits), 'models_included': False, 'raw_audio_included': False}))
        shutil.copy2(ROOT / 'LICENSE', temp / 'LICENSE')
        with (temp / 'models.csv').open('w', newline='') as out:
            writer = csv.writer(out); writer.writerow(['fold', 'objective', 'seed', 'checkpoint', 'epoch'])
            for key, _, fold, method, seed, cal in fits:
                writer.writerow([f'fold{fold:02d}', LABELS.get(method, method), seed, key + '/best.pt', cal['checkpoint_epoch']])
        (temp / 'README.md').write_text(f'''---\nlicense: apache-2.0\npipeline_tag: audio-classification\ntags:\n- bioacoustics\n- killer-whale\n- passive-acoustic-monitoring\n---\n\n# OrcaTCA\n\nKiller whale detection across underwater recording collections.\n\n**{len(fits)} frozen models** | 5-second annotated windows | 16 kHz mono input\n\n- `best_models.tar.gz`: trained checkpoints.\n- `training-results.zip`: frozen configuration, predictions and calibration records.\n- `models.csv`: objective, seed and checkpoint index.\n\nRun: `{name}`. See the [source and training instructions](https://github.com/soundai2016/orcatca) and [recording archive](https://doi.org/10.25921/15ey-mh50).\n ''' + ('\n## Recorded study results\n\n| Held-out group | Projected flags | Observed flags |\n|---|---:|---:|\n| Scripps | 0.69% | 8.07% |\n| JASCO–ONC | 1.02% | 3.08% |\n\nSouthern Resident window recall: 43.2% (1% rule) and 77.4% (5% rule). The [source repository](https://github.com/soundai2016/orcatca) provides reproduction code.\n' if paper else ''), encoding='utf-8')
        publish(temp, target, overwrite)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    print(f'Exported {len(fits)} completed fits to {target}')
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=ROOT)
    parser.add_argument('--name', required=True)
    parser.add_argument('--out', type=Path, help='Release directory (default: WORKSPACE/huggingface)')
    parser.add_argument('--no-overwrite', action='store_true',
                        help='Fail if a generated release file already exists; default replaces generated files only')
    args = parser.parse_args()
    try:
        export(args.workspace, args.name, args.out, overwrite=not args.no_overwrite)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
