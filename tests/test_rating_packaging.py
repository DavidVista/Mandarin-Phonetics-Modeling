"""Pinned rating bytes survive checkout and incremental package builds."""
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from phonetics.research.rating_source import SOURCE_FILES, SOURCE_PIN, read_human_source

DATASET = Path('datasets/phonology-rating-similarity/li-2022-v1')


class RatingPackagingTests(unittest.TestCase):
    def test_autocrlf_checkout_preserves_pinned_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            subprocess.run(['git', 'init', '-q', str(root)], check=True, capture_output=True)
            (root / '.gitattributes').write_bytes((PROJECT / '.gitattributes').read_bytes())
            shutil.copytree(PROJECT / DATASET, root / DATASET)
            command = ['git', '-C', str(root), '-c', 'core.autocrlf=true']
            subprocess.run([*command, 'add', '.gitattributes', str(DATASET)],
                           check=True, capture_output=True)
            checkout = root / 'checkout'
            subprocess.run([*command, 'checkout-index', '--all', '--prefix=' + checkout.as_posix() + '/'],
                           check=True, capture_output=True)
            for name in SOURCE_FILES:
                self.assertEqual((checkout / DATASET / name).read_bytes(),
                                 (PROJECT / DATASET / name).read_bytes(), name)
            self.assertEqual(read_human_source(checkout / DATASET, SOURCE_PIN)[1], SOURCE_PIN)

    @unittest.skipUnless(importlib.util.find_spec('setuptools'), 'wheel build requires setuptools')
    def test_incremental_wheel_drops_removed_modules_and_refreshes_ratings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ('setup.py', 'pyproject.toml', 'MANIFEST.in'):
                shutil.copyfile(PROJECT / name, root / name)
            shutil.copytree(PROJECT / 'src', root / 'src',
                            ignore=shutil.ignore_patterns('__pycache__', '*.egg-info'))
            shutil.copytree(PROJECT / DATASET, root / DATASET)
            built = root / 'build/lib/phonetics/research'
            (built / 'human_source').mkdir(parents=True)
            (built / 'dimsim_human_agreement.py').write_text('raise RuntimeError("stale module")\n', encoding='utf-8')
            for name in SOURCE_FILES:
                (built / 'human_source' / name).write_bytes(b'STALE')
            process = subprocess.run([sys.executable, 'setup.py', 'bdist_wheel'], cwd=root,
                                     capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            with zipfile.ZipFile(next((root / 'dist').glob('*.whl'))) as wheel:
                self.assertNotIn('phonetics/research/dimsim_human_agreement.py', wheel.namelist())
                for name in SOURCE_FILES:
                    self.assertEqual(wheel.read('phonetics/research/human_source/' + name),
                                     (PROJECT / DATASET / name).read_bytes(), name)


if __name__ == '__main__':
    unittest.main()
