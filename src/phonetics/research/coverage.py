"""Evaluation-population coverage, independent of model extraction."""
from collections import Counter, defaultdict
import csv
from html import escape
import json
from pathlib import Path
import re

from ..artifacts import sha256_file, write_json
from ..bundles import seal_bundle, staging_directory
from ..evaluation.geometry_bundle import validate_geometry_bundle


def coverage_tables(counts, characters):
    """Retained syllables and occurrences for inclusive support thresholds."""
    if not counts or set(counts) != set(characters):
        raise ValueError('Coverage requires a nonempty matching reading inventory')
    if any(n < 1 or not characters[s] or len(characters[s]) > n for s, n in counts.items()):
        raise ValueError('Invalid occurrence or character support')
    total = sum(counts.values())

    def row(selection):
        selected = list(selection)
        occurrences = sum(counts[s] for s in selected)
        return dict(syllables=len(selected), syllable_percent=100 * len(selected) / len(counts),
                    occurrences=occurrences, occurrence_percent=100 * occurrences / total)

    curves = []
    for measure, support in (('occurrences', counts),
                             ('characters', {s: len(characters[s]) for s in counts})):
        syllable_bins = Counter(support.values())
        occurrence_bins = Counter()
        for s, value in support.items():
            occurrence_bins[value] += counts[s]
        ns, no = len(counts), total
        for threshold in range(1, max(support.values()) + 1):
            curves.append(dict(measure=measure, minimum=threshold, syllables=ns,
                               syllable_percent=100 * ns / len(counts), occurrences=no,
                               occurrence_percent=100 * no / total))
            ns -= syllable_bins[threshold]
            no -= occurrence_bins[threshold]
    predicates = [
        ('All eligible syllables', lambda s: True),
        ('Occurrences > 10', lambda s: counts[s] > 10),
        ('Characters >= 2', lambda s: len(characters[s]) >= 2),
        ('Characters >= 3', lambda s: len(characters[s]) >= 3),
        ('Occurrences > 10 and characters >= 3',
         lambda s: counts[s] > 10 and len(characters[s]) >= 3),
    ]
    summary = [dict(condition=label, **row(s for s in counts if predicate(s)))
               for label, predicate in predicates]
    return curves, summary


def _write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def publish_coverage(input_root, manifest_sha256, output, *, font_scale=1.0):
    """Validate inputs and publish a new sealed coverage report."""
    root, target = Path(input_root).absolute(), Path(output).absolute()
    resolved_root, resolved_target = root.resolve(), target.resolve()
    if (resolved_root == resolved_target or resolved_root in resolved_target.parents
            or resolved_target in resolved_root.parents):
        raise ValueError('Coverage output must be separate from its input bundle')
    if not isinstance(manifest_sha256, str) or not re.fullmatch('[0-9a-f]{64}', manifest_sha256):
        raise ValueError('A lowercase SHA256 manifest pin is required')
    if sha256_file(root / 'manifest.json') != manifest_sha256:
        raise ValueError('Evaluation manifest pin mismatch')
    manifest = validate_geometry_bundle(root)
    inventory = json.loads((root / 'inventory.json').read_text(encoding='utf-8'))
    excluded = set(inventory['excluded_by_list'])
    eligible = set(inventory['eligible'])
    counts, characters = Counter(), defaultdict(set)
    occurrence_ids = set()
    observed_counts = Counter()
    with (root / 'occurrences.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            item = json.loads(line)
            reading, character = item['pinyin'], item['character']
            if (item['occurrence_id'] in occurrence_ids or reading not in eligible
                    or not item['initial'] or len(character) != 1):
                raise ValueError('Invalid or duplicate evaluation occurrence')
            occurrence_ids.add(item['occurrence_id'])
            observed_counts[reading] += 1
            if reading not in excluded:
                counts[reading] += 1
                characters[reading].add(character)
    if set(observed_counts) != eligible:
        raise ValueError('Occurrence inventory differs from evaluation inventory')
    expected = manifest['identity']['occurrence_counts']
    if (sum(observed_counts.values()) != expected['eligible']
            or sum(observed_counts[s] for s in excluded) != expected['excluded_by_list']):
        raise ValueError('Occurrence counts differ from evaluation manifest')
    curves, summary = coverage_tables(counts, characters)
    from ..visualization.core import load_protocol
    from ..visualization.coverage import render_coverage
    protocol = load_protocol(style_overrides={'font_scale': font_scale,
                                            'content': {'annotations': True}})
    identity = dict(evaluation_manifest_sha256=manifest_sha256,
                    evaluation_identity_sha256=manifest['identity_sha256'],
                    population='nonzero_initial_after_configured_exclusions_before_model_UNK',
                    syllables=len(counts), occurrences=sum(counts.values()),
                    threshold_policy='inclusive; >10 means minimum 11',
                    character_policy='unique characters per tone-labelled syllable',
                    implementation_sha256={
                        'calculation': sha256_file(Path(__file__)),
                        'rendering': sha256_file(Path(__file__).parents[1] / 'visualization/coverage.py')},
                    style_sha256=protocol.style_hash, registry_sha256=protocol.registry_hash,
                    style_overrides=protocol.style_overrides)
    with staging_directory(target) as stage:
        _write_csv(stage / 'coverage.csv', curves)
        _write_csv(stage / 'threshold-summary.csv', summary)
        _write_csv(stage / 'syllables.csv', [dict(pinyin=s, occurrences=counts[s],
                    characters=len(characters[s])) for s in sorted(counts)])
        write_json(stage / 'provenance.json', identity)
        render_coverage(stage / 'figures', curves, protocol, identity)
        # Reauthenticate the source before publishing results derived from it.
        if sha256_file(root / 'manifest.json') != manifest_sha256:
            raise ValueError('Evaluation manifest changed during coverage report')
        validate_geometry_bundle(root)
        headers = '<tr><th>Condition</th><th>Syllables</th><th>Syllables (%)</th><th>Occurrences</th><th>Occurrences (%)</th></tr>'
        body = ''.join('<tr><td>' + escape(r['condition']) + '</td>' + ''.join(
            '<td>' + (f'{r[k]:.2f}' if k.endswith('percent') else f'{r[k]:,}') + '</td>'
            for k in ('syllables', 'syllable_percent', 'occurrences', 'occurrence_percent'))
            + '</tr>' for r in summary)
        images = ''.join(f'<section><h2>{title}</h2><img style="max-width:100%" src="figures/{stem}.png" alt="{title}"></section>'
            for stem, title in [('coverage-occurrences', 'Occurrence coverage'),
                                ('coverage-characters', 'Character coverage')])
        (stage / 'coverage.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<title>Evaluation coverage</title><body><h1>Evaluation coverage</h1>'
            '<p>Retained coverage at or above each threshold. Zero-initial and configured exclusions applied; before model-specific UNK filtering. Characters are counted separately for each tone-labelled syllable.</p>'
            f'<table>{headers}{body}</table>{images}'
            '<p><a href="coverage.csv">Coverage CSV</a> | <a href="threshold-summary.csv">Threshold summary</a> | <a href="provenance.json">Provenance</a></p></body></html>', encoding='utf-8')
        seal_bundle(stage, 'evaluation_coverage_report', identity)
    return target
