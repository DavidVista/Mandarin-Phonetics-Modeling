"""Load verified phonological ratings from the checkout or a portable SDK."""
import csv
import hashlib
import io
import json
from pathlib import Path

SOURCE_PIN = '66699e0adce2e792aef3faa2975421653ca4f0caba53b08dad0ca5c19fe78250'
SOURCE_FILES = ('readings.csv', 'similarity.csv', 'source.json', 'verification.json')


def source_root():
    """Prefer the canonical dataset; installed SDKs carry a generated copy."""
    canonical = Path(__file__).resolve().parents[3] / 'datasets/phonology-rating-similarity/li-2022-v1'
    root = canonical if canonical.is_dir() else Path(__file__).with_name('human_source')
    read_human_source(root, SOURCE_PIN)
    if not (root / 'verification.json').is_file():
        raise ValueError('Human ratings verification metadata is missing')
    return root


def read_human_source(root, expected_source_sha256=None):
    root = Path(root)
    metadata = (root / 'source.json').read_bytes()
    pin = hashlib.sha256(metadata).hexdigest()
    if expected_source_sha256 is not None and pin != expected_source_sha256:
        raise ValueError('Human ratings source SHA256 mismatch')
    source = json.loads(metadata)
    for name in ('readings.csv', 'similarity.csv'):
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != source['files'][name]:
            raise ValueError(f'Checksum mismatch: {name}')
    return source, pin


def read_source_csv(root, source, name, fields):
    payload = (Path(root) / name).read_bytes()
    if hashlib.sha256(payload).hexdigest() != source['files'][name]:
        raise ValueError(f'Checksum mismatch: {name}')
    reader = csv.DictReader(io.StringIO(payload.decode('utf-8'), newline=''))
    if reader.fieldnames != fields:
        raise ValueError(f'Invalid columns: {name}')
    rows = list(reader)
    if any(set(row) != set(fields) or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f'Invalid row: {name}')
    return rows
