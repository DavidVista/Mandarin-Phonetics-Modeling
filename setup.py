"""Generate portable rating resources from the canonical dataset at build time."""
from pathlib import Path
import hashlib
import json
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithRatings(build_py):
    def run(self):
        super().run()
        root = Path(__file__).resolve().parent
        # Incremental builds must not retain modules removed from the sources.
        built_package = Path(self.build_lib) / 'phonetics'
        for module in built_package.rglob('*.py'):
            if not (root / 'src/phonetics' / module.relative_to(built_package)).is_file():
                module.unlink()
        source = root / 'datasets/phonology-rating-similarity/li-2022-v1'
        metadata = (source / 'source.json').read_bytes()
        if hashlib.sha256(metadata).hexdigest() != '66699e0adce2e792aef3faa2975421653ca4f0caba53b08dad0ca5c19fe78250':
            raise ValueError('Human ratings source SHA256 mismatch')
        for name, expected in json.loads(metadata)['files'].items():
            if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Checksum mismatch: {name}')
        target = Path(self.build_lib) / 'phonetics/research/human_source'
        target.mkdir(parents=True, exist_ok=True)
        for name in ('readings.csv', 'similarity.csv', 'source.json', 'verification.json'):
            shutil.copyfile(source / name, target / name)


setup(cmdclass={'build_py': BuildWithRatings})
