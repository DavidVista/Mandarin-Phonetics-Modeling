"""Seedwise report products, independent of their renderers."""
import numpy as np

AXES = ('Controlled match', 'Trade-off', 'Same mask: 000', 'Same mask: Others')
CONTROL = 'Acoustic targets'


def acoustic_control_source(experiment_root, experiment, source_root, source_pin, labels):
    """Read authenticated supervision bytes from the pinned experiment bundle.

    Legacy source arguments are ignored; the experiment is the sole authority.
    """
    import io
    import json
    from ..bundles import content_hash
    from ..evaluation.encoder_extraction import pinned_bytes
    from .reference_geometry import _cosine_distances
    prepared = json.loads(pinned_bytes(experiment_root, 'prepared_manifest.json',
                                     experiment['identity']['prepared_manifest_sha256']))
    if (prepared.get('bundle_type') != 'character_prepared'
            or content_hash(prepared.get('identity')) != prepared.get('identity_sha256')
            or not isinstance(prepared['identity'].get('acoustic_manifest_sha256'), str)
            or len(prepared['identity']['acoustic_manifest_sha256']) != 64
            or any(c not in '0123456789abcdef' for c in prepared['identity']['acoustic_manifest_sha256'])):
        raise ValueError('acoustic control source differs from the experiment supervision provenance')
    data = {}
    for name in ('targets.npy', 'labels.json'):
        expected = experiment['artifacts'][name]
        data[name] = pinned_bytes(experiment_root, name, expected)
        if prepared['artifacts'].get(name) != expected:
            raise ValueError('acoustic control targets differ from the experiment supervision bytes')
    inventory = json.loads(data['labels.json'])
    vectors = np.load(io.BytesIO(data['targets.npy']), allow_pickle=False).astype(np.float64)
    if (not isinstance(inventory, list) or not all(isinstance(label, str) for label in inventory)
            or len(set(inventory)) != len(inventory) or vectors.ndim != 2
            or vectors.shape[0] != len(inventory) or vectors.shape[1] == 0
            or not np.isfinite(vectors).all()):
        raise ValueError('invalid experiment acoustic targets')
    source = dict(zip(inventory, vectors))
    if set(labels) - source.keys():
        raise ValueError('acoustic control source is missing report readings')
    return _cosine_distances(labels, source), {
        'source': 'experiment supervision targets',
        'acoustic_manifest_sha256': prepared['identity']['acoustic_manifest_sha256'],
        'artifacts': {name: experiment['artifacts'][name] for name in data},
    }


def agreement_records(tables, *, seed=None):
    rows = []
    for table, dimension, mapping in (
        ('dimsim_agreement', 'slice', {x: x for x in AXES[:2]}),
        ('same_mask_breakdown', 'scope', {'Same mask 000': AXES[2],
                                        'Same mask excluding 000': AXES[3]}),
    ):
        for row in tables[table]:
            if row[dimension] in mapping:
                rows.append(dict(seed=seed, system=row['system'], metric=mapping[row[dimension]],
                                 value=row['agreement'], comparisons=row['comparisons'],
                                 reference_ties=row['dimsim_ties'], model_ties=row.get('model_ties')))
    for row in tables.get('pairwise_spearman', []):
        rows.append(dict(seed=seed, system=row['system'], metric='Spearman', value=row['spearman'],
                         comparisons=row['pairs'], reference_ties=None, model_ties=None))
    return rows


def aggregate(rows, systems, metrics, seeds, *, fixed=()):
    """Keep support per view; deterministic views never supply training-seed SD."""
    result = []
    for system in systems:
        for metric in metrics:
            selected = [r for r in rows if r['system'] == system and r['metric'] == metric]
            if [r['seed'] for r in selected] != list(seeds):
                raise ValueError(f'Missing or duplicate seed metrics: {system} / {metric}')
            values = [r['value'] for r in selected if r['value'] is not None]
            result.append(dict(system=system, metric=metric,
                mean=float(np.mean(values)) if values else None,
                sd=float(np.std(values, ddof=1)) if len(values) > 1 and system not in fixed else None,
                training_seeds=0 if system in fixed else len(values),
                support=[{k: v for k, v in r.items() if k not in ('system', 'metric', 'value')} for r in selected]))
    return result


def matched_acoustic(labels, components, reference, acoustic, full_match, tolerance):
    from ..evaluation.reference_geometry import evaluate_geometry
    matrix = np.asarray(acoustic, dtype=float).copy()
    np.fill_diagonal(matrix, np.where(full_match, 0., np.nan))
    tables, _ = evaluate_geometry(labels, components, np.stack([reference, matrix]),
        systems=('DIMSIM', CONTROL), tolerance=tolerance, contextual=True)
    return [r for r in agreement_records(tables) if r['system'] == CONTROL]


def property_records(full_match_rows, polyphony_rows, core, models, seeds):
    """Equal reading weight for homophony; preserve existing polyphony hierarchy."""
    rows = []
    for seed in seeds:
        for model in models:
            selected = [r for r in full_match_rows if r['seed'] == seed and r['system'] == model
                        and r['estimator'] == 'different_characters' and r['pinyin'] in core]
            if len(selected) != len(core) or len({r['pinyin'] for r in selected}) != len(core):
                raise ValueError(f'Incomplete Core homophony support: {model} / {seed}')
            valid = [r for r in selected if r['candidates'] > 0]
            rates = [(r['wins'] + .5*r['ties']) / r['candidates'] for r in valid]
            rows.append(dict(seed=seed, system=model, metric='Homophony',
                             value=float(np.mean(rates)) if rates else None,
                             readings=len(valid), core_readings=len(core),
                             comparisons=sum(r['candidates'] for r in valid)))
            p = [r for r in polyphony_rows if r['seed'] == seed and r['system'] == model
                 and r['slice'] == 'main' and r['population'] == 'main']
            if len(p) != 1:
                raise ValueError(f'Missing main polyphony metric: {model} / {seed}')
            rows.append(dict(seed=seed, system=model, metric='Polyphony', value=p[0]['score'],
                             characters=p[0]['characters'], pairs=p[0]['pairs']))
    return rows


def radar_groups(architecture, models):
    """BERT keeps the validated evaluation order; optional BiLSTM groups are atomic."""
    if architecture == 'BERT':
        return [('bert-dimsim-agreement-radar', [list(models) + [CONTROL]])], []
    requested = [
        ('bilstm-objectives-dimsim-agreement-radar',
         [['syllable', 'components', 'acoustic', 'components-acoustic-lambda-3', CONTROL]]),
        ('bilstm-lambda-dimsim-agreement-radar',
         [['components', *[f'components-acoustic-lambda-{v}' for v in (1, 3, 10)]]]),
        ('bilstm-alignment-pairs-dimsim-agreement-radar',
         [['syllable', 'syllable-acoustic-lambda-1'], ['components', 'components-acoustic-lambda-1']]),
    ]
    groups, skipped = [], []
    for stem, panels in requested:
        missing = sorted({s for panel in panels for s in panel} - {*models, CONTROL})
        if missing:
            skipped.append(dict(figure=stem, reason='Missing required modes: ' + ', '.join(missing)))
        else:
            groups.append((stem, panels))
    return groups, skipped


def publish_encoder(root, *, architecture, models, seeds, agreement, properties,
                    acoustic, tolerance, provenance):
    """Publish the same products from local and portable SDK report paths."""
    from pathlib import Path
    from ..artifacts import write_json
    from ..visualization.geometry_summaries import write_csv
    from ..visualization.pipeline import render_report_figures
    root = Path(root)
    fixed = ['pretrained-bert', CONTROL]
    acoustic_rows = [dict(r, seed=seed) for seed in seeds for r in acoustic]
    rows = [r for r in agreement if r['system'] in models] + acoustic_rows
    # Reference support, including Full Match availability, must agree on every axis.
    for metric in AXES:
        support = {r['comparisons'] for r in rows if r['metric'] == metric}
        if len(support) != 1:
            raise ValueError(f'Acoustic/encoder comparison support differs: {metric}')
    summary = aggregate(rows, [*models, CONTROL], ['Spearman', *AXES], seeds, fixed=fixed)
    prop_summary = aggregate(properties, models, ['Homophony','Polyphony'], seeds, fixed=fixed)
    write_csv(root/'tables/agreement_summary.csv', summary)
    write_csv(root/'tables/agreement_summary_seedwise.csv', rows)
    write_csv(root/'tables/representation_properties.csv', prop_summary)
    write_csv(root/'tables/representation_properties_seedwise.csv', properties)
    provenance = dict(provenance, tolerance=tolerance,
        acoustic_estimand='Acoustic self-distance = 0; contextual Full Match compares different occurrences of one reading.',
        aggregation='mean and sample SD of seedwise metrics; fixed sources have no training-seed SD')
    rendered = render_report_figures(root, 'geometry', architecture,
        comparison_models=[*models, CONTROL], fixed_systems=fixed, provenance=provenance)
    stems = [path.relative_to(root).as_posix() for path in rendered.paths if path.suffix == '.png']
    write_json(root/'data/geometry_summaries.json',dict(figures=stems,skipped=rendered.skipped,
        aggregation=provenance['aggregation'],tolerance=tolerance,acoustic_estimand=provenance['acoustic_estimand'],
        homophony='Core: >10 occurrences and >=3 characters in every seed; equal reading weight; different-character mean distance versus one-component differences (011/101/110); ties receive half credit',
        polyphony='Main slice: >=2 occurrences per reading; triples within directions, directions within reading pairs, pairs within characters, equal character weight; matched controls retained separately'))
    from ..visualization.geometry_summaries import add_agreement_table
    add_agreement_table(root/'encoder_geometry.html', summary, [*models, CONTROL])
    page = root/'encoder_geometry.html'
    text = page.read_text(encoding='utf-8')
    marker = '</body>' if '</body>' in text else '</html>'
    links = ' · '.join(f'<a href="tables/{name}.csv">{label}</a>' for name,label in (
        ('agreement_summary','DIMSIM summary'),('agreement_summary_seedwise','DIMSIM by seed'),
        ('representation_properties','Representation properties'),('representation_properties_seedwise','Properties by seed')))
    note = '<p>'+provenance['acoustic_estimand']+' Matching comparison support does not equate these estimands.</p>'
    note += '<p>'+links+' · <a href="data/geometry_summaries.json">Definitions and support</a></p>'
    page.write_text(text.replace(marker,note+marker),encoding='utf-8')
    return stems
