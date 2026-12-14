"""Exercise release replacement using completed, receipt-checked fit fixtures."""

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile
import unittest
from unittest import mock
from zipfile import ZipFile

import yaml

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("export_release", ROOT / "scripts/export_release.py")
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(root):
    return {p.relative_to(root).as_posix(): digest(p)
            for p in root.rglob('*') if p.is_file()}


class TestRelease(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.workspace = Path(self.tmp.name) / 'workspace'
        self.name = 'completed_test_suite'
        self.suite = self.workspace / 'runs' / self.name
        self.fit = self.suite / 'fold00/natural_mixstyle_s17'
        self.proto = self.workspace / 'state/protocol'
        self.fit.mkdir(parents=True)
        self.proto.mkdir(parents=True)
        self.target = self.workspace / 'huggingface'
        cfg = {'name': self.name, 'experiment': {
            'methods': ['natural_mixstyle'], 'seeds': [17], 'folds': 1}}
        (self.suite / 'config.yaml').write_text(yaml.safe_dump(cfg))
        self.write_json(self.suite / 'config.json', {'config': cfg})
        manifest = self.proto / 'fold00.jsonl.gz'
        manifest.write_bytes(gzip.compress(b'{"id":"test-window"}\n', mtime=0))
        self.write_json(self.proto / 'complete.json', {
            'files': {manifest.name: digest(manifest)},
            'folds': [{'manifest': manifest.name}]})
        weight = self.fit / 'best.pt'
        weight.write_bytes(b'checkpoint fixture checked by the original receipt contract')
        predictions = {}
        for role in ('select_best', 'calibration', 'holdout'):
            path = self.fit / (role + '.jsonl.gz')
            path.write_bytes(gzip.compress(b'{"id":"test-window","score":0.5}\n', mtime=0))
            predictions[role] = digest(path)
        self.write_json(self.fit / 'status.json', {'status': 'completed', 'identity': 'fixture-17'})
        self.write_json(self.fit / 'calibration.json', {
            'identity': 'fixture-17', 'best_sha256': digest(weight), 'checkpoint_epoch': 2,
            'select_best_predictions_sha256': predictions['select_best'],
            'calibration_predictions_sha256': predictions['calibration']})
        self.write_json(self.fit / 'holdout.json', {
            'identity': 'fixture-17', 'best_sha256': digest(weight),
            'manifest_sha256': digest(manifest), 'predictions_sha256': predictions['holdout']})

    @staticmethod
    def write_json(path, value):
        path.write_text(json.dumps(value), encoding='utf-8')

    def export(self, **kwargs):
        return release.export(self.workspace, self.name, **kwargs)

    def test_default_overwrite_preserves_unrelated_files_and_inputs(self):
        source_before = (snapshot(self.suite), snapshot(self.proto))
        self.export()
        (self.target / 'notes.txt').write_text('Keep this user file')
        (self.target / '.git').mkdir()
        (self.target / '.git/config').write_text('Keep repository metadata')
        (self.target / 'models.csv').write_text('old release index')
        self.export()
        self.assertEqual((self.target / 'notes.txt').read_text(), 'Keep this user file')
        self.assertEqual((self.target / '.git/config').read_text(), 'Keep repository metadata')
        self.assertIn('fold00,binary,17', (self.target / 'models.csv').read_text())
        self.assertEqual(source_before, (snapshot(self.suite), snapshot(self.proto)))
        with tarfile.open(self.target / 'best_models.tar.gz') as archive:
            self.assertEqual(archive.getnames(), ['fold00/natural_mixstyle_s17/best.pt'])
            self.assertEqual(archive.extractfile(archive.getmembers()[0]).read(),
                             (self.fit / 'best.pt').read_bytes())
        with ZipFile(self.target / 'training-results.zip') as archive:
            self.assertIn('runs/fold00/natural_mixstyle_s17/calibration.json', archive.namelist())
            self.assertIn('state/protocol/complete.json', archive.namelist())
            self.assertFalse(any(name.endswith('.pt') for name in archive.namelist()))
        self.assertNotIn('Recorded study results', (self.target / 'README.md').read_text())

    def test_no_overwrite_leaves_existing_release_unchanged(self):
        self.export()
        previous = snapshot(self.target)
        with self.assertRaisesRegex(FileExistsError, 'no-overwrite'):
            self.export(overwrite=False)
        self.assertEqual(previous, snapshot(self.target))

    def test_no_overwrite_allows_unrelated_files(self):
        self.target.mkdir()
        (self.target / 'notes.txt').write_text('Keep')
        self.export(overwrite=False)
        self.assertEqual((self.target / 'notes.txt').read_text(), 'Keep')
        self.assertTrue((self.target / 'models.csv').is_file())

    def test_bad_receipt_keeps_previous_release(self):
        self.export()
        previous = snapshot(self.target)
        (self.fit / 'calibration.jsonl.gz').write_bytes(b'changed prediction file')
        with self.assertRaisesRegex(ValueError, 'Original receipt differs'):
            self.export()
        self.assertEqual(previous, snapshot(self.target))

    def test_replacement_failure_rolls_back_old_and_new_files(self):
        self.target.mkdir()
        (self.target / 'training-results.zip').write_bytes(b'previous archive')
        (self.target / 'notes.txt').write_text('Keep')
        previous = snapshot(self.target)
        replace = Path.replace

        def fail_index(path, destination):
            if path.name == 'models.csv' and path.parent.name.startswith('.release-'):
                raise OSError('injected publication failure')
            return replace(path, destination)

        with mock.patch.object(Path, 'replace', fail_index):
            with self.assertRaisesRegex(OSError, 'injected publication failure'):
                self.export()
        self.assertEqual(previous, snapshot(self.target))
        self.assertFalse(list(self.workspace.glob('.release-*')))

    def test_source_directory_and_symlink_destinations_are_rejected(self):
        for name in release.PROTECTED:
            with self.subTest(directory=name):
                with self.assertRaisesRegex(ValueError, 'outside source'):
                    self.export(target=self.workspace / name / 'release')
        with self.assertRaisesRegex(ValueError, 'outside source'):
            self.export(target=self.workspace)
        real = self.workspace / 'external-release'
        real.mkdir()
        linked = self.workspace / 'linked-release'
        linked.symlink_to(real, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            self.export(target=linked)
        self.target.mkdir()
        (self.target / 'models.csv').symlink_to(self.suite / 'config.json')
        with self.assertRaisesRegex(ValueError, 'Unsafe release output'):
            self.export()

    def test_recorded_name_requires_paper_checkpoint_identity(self):
        cfg = yaml.safe_load((self.suite / 'config.yaml').read_text())
        cfg['name'] = release.RECORDED
        (self.suite / 'config.yaml').write_text(yaml.safe_dump(cfg))
        self.write_json(self.suite / 'config.json', {'config': cfg})
        recorded = self.suite.with_name(release.RECORDED)
        self.suite.rename(recorded)
        with self.assertRaisesRegex(ValueError, 'do not match the paper snapshot'):
            release.export(self.workspace, release.RECORDED)
        self.assertFalse(self.target.exists())

    def test_custom_frozen_protocol_destination_is_rejected(self):
        custom = self.workspace / 'frozen_inputs'
        self.proto.rename(custom)
        cfg = yaml.safe_load((self.suite / 'config.yaml').read_text())
        cfg['input_reference'] = {
            'protocol_complete': 'frozen_inputs/complete.json',
            'protocol_sha256': digest(custom / 'complete.json')}
        (self.suite / 'config.yaml').write_text(yaml.safe_dump(cfg))
        self.write_json(self.suite / 'config.json', {'config': cfg})
        previous = snapshot(custom)
        with self.assertRaisesRegex(ValueError, 'frozen protocol directory'):
            self.export(target=custom)
        self.assertEqual(previous, snapshot(custom))


if __name__ == '__main__':
    unittest.main()
