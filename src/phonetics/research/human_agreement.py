"""Nonzero-initial Li ratings evaluated against aligned syllable matrices."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev
import csv
import json
import math

import numpy as np
from scipy.stats import spearmanr

from .dimsim_human_agreement import read_human_source, _read_csv
from ..pinyin import parse_components, validate_canonical_label
from ..evaluation.reference_geometry import component_masks

SOURCE_PIN = '66699e0adce2e792aef3faa2975421653ca4f0caba53b08dad0ca5c19fe78250'
CASES = ('All triples', 'Controlled match', 'Trade-off', 'Same mask', 'Same mask 000', 'Same mask others')
POLICY = {
    'source_sha256': SOURCE_PIN, 'samples': ['378', '91'],
    'population': 'nonzero_initial_pairs_and_triples',
    'human_distance': '8 - mean similarity',
    'reading_aggregation': 'equal character-pair mean; equal retained reading-pair weights',
    'diagonal': 'zero self-distance in the diagnostic syllable projection; primary matrices unchanged',
    'triples': 'distinct objects; anchor and unordered candidate pair',
    'ties': 'human ties excluded; system ties half credit',
}


def coverage_rows(tables):
    rows = [dict(system=r['system'], case=r['slice'], total=r['triples'], comparisons=r['comparisons'],
                 reference_ties=r['dimsim_ties']) for r in tables['dimsim_agreement']]
    for system in dict.fromkeys(r['system'] for r in tables['same_mask_agreement']):
        for name, is_zero in [('Same mask 000', True), ('Same mask others', False)]:
            selected = [r for r in tables['same_mask_agreement'] if r['system']==system and (r['mask']=='000')==is_zero]
            rows.append(dict(system=system, case=name, total=sum(r['triples'] for r in selected),
                             comparisons=sum(r['comparisons'] for r in selected), reference_ties=sum(r['dimsim_ties'] for r in selected)))
    return rows


def publish_primary_coverage(root, tables, *, tolerance, rows=None):
    from html import escape
    rows = coverage_rows(tables) if rows is None else rows
    root = Path(root)
    with (root/'tables/comparison_coverage.csv').open('w', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    selected = [r for r in rows if r['system']=='DIMSIM']
    table = '<section><h2>Comparison coverage</h2><p>DIMSIM reference; tolerance '+str(tolerance)+'. Total triples → comparisons excluding reference ties. Counts are not summed over seeds.</p><div style="overflow-x:auto"><table><tr><th>Seed</th><th>Case</th><th>Total → reference strict</th></tr>'
    table += ''.join('<tr><td>'+str(r.get('seed','—'))+'</td><td>'+escape(r['case'])+'</td><td>'+f"{r['total']:,} → {r['comparisons']:,}"+'</td></tr>' for r in selected)
    table += '</table></div><p><a href="tables/comparison_coverage.csv">Coverage CSV</a></p></section>'
    for name in ('reference_geometry.html','encoder_geometry.html'):
        path=root/name
        if path.exists():
            html=path.read_text(encoding='utf-8')
            # Append outside existing scripts; all primary metrics and views are preserved.
            marker = '</body>' if '</body>' in html else '</html>'
            path.write_text(html.replace(marker,table+marker),encoding='utf-8')


def load_source():
    root = Path(__file__).with_name('human_source')
    source, pin = read_human_source(root, SOURCE_PIN)
    readings = {}
    for row in _read_csv(root, source, 'readings.csv', ['character', 'pinyin']):
        c, p = row['character'], validate_canonical_label(row['pinyin'])
        if len(c) != 1 or c in readings:
            raise ValueError('invalid human reading identity')
        readings[c] = p
    scores = {}
    for row in _read_csv(root, source, 'similarity.csv', ['character_a', 'character_b', 'human_similarity']):
        a, b = sorted((row['character_a'], row['character_b']))
        value = float(row['human_similarity'])
        if a == b or a not in readings or b not in readings or (a, b) in scores or not 1 <= value <= 7:
            raise ValueError('invalid human similarity pair')
        scores[a, b] = 8 - value
    if set(scores) != set(combinations(sorted(readings), 2)):
        raise ValueError('incomplete human rating matrix')
    return readings, scores, source


def evaluate(labels, distances, systems, *, seed, tolerance):
    """Evaluate one shared seed view; matrix diagonals are not modified in place."""
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('invalid human agreement tolerance')
    if len(set(labels)) != len(labels) or len(set(systems)) != len(systems) or not systems:
        raise ValueError('human agreement requires unique labels and systems')
    matrices = np.asarray(distances, dtype=np.float64)
    if matrices.shape != (len(systems), len(labels), len(labels)):
        raise ValueError('human agreement matrix shape differs from inventory')
    off = ~np.eye(len(labels), dtype=bool)
    if (not np.isfinite(matrices[:, off]).all() or (matrices[:, off] < 0).any()
            or not np.allclose(matrices, matrices.transpose(0, 2, 1), atol=tolerance, rtol=0, equal_nan=True)):
        raise ValueError('human agreement requires finite symmetric nonnegative pair distances')
    readings, scores, _ = load_source()
    expected = sorted({p for p in readings.values() if parse_components(p).initial})
    available = set(labels) & set(expected)
    lookup = {p: i for i, p in enumerate(labels)}
    characters = sorted(c for c, p in readings.items() if p in available)
    grouped = defaultdict(list)
    for a, b in combinations(characters, 2):
        x, y = readings[a], readings[b]
        if x != y:
            grouped[tuple(sorted((x, y)))].append(scores[a, b])
    rows, pair_rows = [], []
    for sample in ('378', '91'):
        nodes = characters if sample == '378' else sorted(available)
        syllables = [readings[c] for c in nodes] if sample == '378' else nodes
        ids = [lookup[p] for p in syllables]
        model = matrices[:, ids][:, :, ids].copy()
        # Identical syllables denote one diagnostic object, even for distinct characters.
        same = np.equal.outer(syllables, syllables)
        model[:, same] = 0
        human = np.zeros((len(nodes), len(nodes)))
        pairs = list(combinations(range(len(nodes)), 2))
        for a, b in pairs:
            key = tuple(sorted((nodes[a], nodes[b])))
            human[a, b] = human[b, a] = scores[key] if sample == '378' else mean(grouped[key])
            for system, matrix in zip(systems, model):
                pair_rows.append(dict(sample=sample, seed=seed, system=system, left=nodes[a], right=nodes[b],
                    reading_left=syllables[a], reading_right=syllables[b], human_distance=human[a, b], distance=matrix[a, b]))
        masks = component_masks([tuple(vars(parse_components(p)).values()) for p in syllables]) if nodes else np.zeros((0, 0))
        total = np.zeros(len(CASES), dtype=int)
        valid = np.zeros(len(CASES), dtype=int)
        wins = np.zeros((len(systems), len(CASES)), dtype=int)
        ties = wins.copy()
        for anchor in range(len(nodes)):
            for a, b in combinations([i for i in range(len(nodes)) if i != anchor], 2):
                low, high = sorted((int(masks[anchor, a]), int(masks[anchor, b])))
                cases = [0]
                if low != high and low & high == low and (7 ^ int(masks[a, b])) == (low ^ high):
                    cases.append(1)
                if low & high != low:
                    cases.append(2)
                if low == high:
                    cases.extend((3, 4 if low == 0 else 5))
                total[cases] += 1
                delta = human[anchor, b] - human[anchor, a]
                if abs(delta) <= tolerance:
                    continue
                valid[cases] += 1
                effect = (model[:, anchor, b] - model[:, anchor, a]) * np.sign(delta)
                for case in cases:
                    wins[:, case] += effect > tolerance
                    ties[:, case] += abs(effect) <= tolerance
        hv = [human[a, b] for a, b in pairs]
        for i, system in enumerate(systems):
            mv = [model[i, a, b] for a, b in pairs]
            rho = float(spearmanr(hv, mv).statistic) if len(set(hv)) > 1 and len(set(mv)) > 1 else None
            base = dict(sample=sample, seed=seed, system=system, pairs=len(pairs),
                        readings=len(available), missing_readings=' '.join(sorted(set(expected) - available)))
            rows.append(dict(**base, metric='Spearman', value=rho, total=len(pairs), comparisons=len(pairs), human_ties=0, system_ties=0))
            for k, name in enumerate(CASES):
                value = float((wins[i, k] + .5 * ties[i, k]) / valid[k]) if valid[k] else None
                rows.append(dict(**base, metric=name, value=value, total=int(total[k]), comparisons=int(valid[k]),
                                 human_ties=int(total[k]-valid[k]), system_ties=int(ties[i, k])))
    return rows, pair_rows


def publish(root, rows, pairs, *, systems, seeds, title, tolerance, inputs, deterministic=(), model_coverage=(), forests=False):
    """Write independent offline HTML, numerical tables and authenticated-source metadata."""
    from ..visualization.human_agreement import render_page
    root = Path(root)
    supports = defaultdict(set)
    for r in pairs:
        supports[r['sample'], r['seed'], r['system']].add((r['left'], r['right']))
    for sample in ('378', '91'):
        reference_support = supports[sample, seeds[0], systems[0]]
        if any(supports[sample, seed, system] != reference_support for seed in seeds for system in systems):
            raise ValueError('human comparison support differs across systems or seeds')
    root.mkdir()
    for name, data in [('metrics.csv', rows), ('pairs.csv', pairs), ('model_coverage.csv', list(model_coverage))]:
        empty_fields = (['sample', 'seed', 'system', 'left', 'right', 'reading_left', 'reading_right', 'human_distance', 'distance']
                        if name == 'pairs.csv' else ['system', 'seed', 'readings', 'characters', 'occurrences', 'excluded_unk'])
        with (root/name).open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]) if data else empty_fields)
            w.writeheader()
            w.writerows(data)
    summaries = []
    for sample in ('378', '91'):
        for system in systems:
            for metric in ('Spearman', *CASES):
                selected = [r for r in rows if (r['sample'], r['system'], r['metric']) == (sample, system, metric)]
                values = [r['value'] for r in selected if r['value'] is not None]
                summaries.append(dict(sample=sample, system=system, metric=metric,
                    mean=mean(values) if values else None,
                    sd=stdev(values) if len(values)>1 and system not in deterministic else None,
                    valid_seed_views=len(values), comparisons=selected[0]['comparisons'] if selected else 0))
    with (root/'summary.csv').open('w', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    _, _, source = load_source()
    verification = json.loads(Path(__file__).with_name('human_source').joinpath('verification.json').read_text(encoding='utf-8'))
    payload = dict(policy=POLICY, source=source, source_verification=verification, systems=list(systems), seeds=list(seeds),
        deterministic=list(deterministic), title=title, tolerance=tolerance, inputs=inputs,
        metrics=rows, summary=summaries, model_coverage=list(model_coverage))
    (root/'results.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    render_page(root/'human_agreement.html', payload)
    if forests:
        from ..visualization.agreement_forests import human_scores, render_forest
        from ..bundles import content_hash
        readings = next(r for r in rows if r['sample']=='378' and r['metric']=='Spearman')
        folder = root/'figures'
        folder.mkdir()
        render_forest(folder, human_scores(summaries), models=[s for s in systems if s!='DIMSIM'],
            architecture=title, reference='Human', seeds=seeds,
            support=f"Li et al. (2022) · {readings['pairs']} nonzero-initial character pairs · {len(seeds)} seeds",
            provenance={'source_digest':content_hash(payload), 'input_pins':inputs, 'human_source_sha256':SOURCE_PIN})
    for name in ('reference_geometry.html', 'encoder_geometry.html'):
        page=root.parent/name
        if page.exists():
            html=page.read_text(encoding='utf-8')
            marker = '</body>' if '</body>' in html else '</html>'
            page.write_text(html.replace(marker, '<p><a href="human-agreement/human_agreement.html">Human agreement</a></p>'+marker),encoding='utf-8')
