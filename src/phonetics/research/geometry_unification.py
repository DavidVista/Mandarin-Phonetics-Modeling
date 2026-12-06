"""Manifest-pinned geometry reports; no training or extraction is performed.

The same numerical contract accepts one or many reports. Populations are never
intersected: incompatible protocols produce separately labelled report panels.
"""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from ..artifacts import sha256_file, write_json
from ..bundles import content_hash, seal_bundle, staging_directory, validate_bundle
from ..evaluation.reference_geometry import component_masks
from ..objectives import parse_model_id

BASELINE = 'Component mismatch count'
FIXED = {'DIMSIM', 'pretrained-bert', BASELINE, 'Acoustic targets', 'Wav2vec2 base', 'Wav2vec2 zh-cn'}
SOURCE_ADAPTERS = {
    '572fa22703491a9fc41ad21c1d09f5af988ed4630259be8060606b58b2237809',
    '73719904b1a8b27dad5dd312a6641f7aa5b11379b691387d2586bb1cb6b4d00b',
    '3cd48cef9735ffda0628f48407cdeeb5657ab24db3877f89748f217f2314a3cd',
}
TRANSITIONS = {
    'Initial': ((0, 4), (1, 5), (2, 6)),
    'Final': ((0, 2), (1, 3), (4, 6)),
    'Tone': ((0, 1), (2, 3), (4, 5)),
}
DEFINITIONS = {
    'component_gain': 'Equal mean of three mask-mean distance reductions; no transition to 111.',
    'shares': 'Shares of the sum of three gains, not learned weights. Missing if any gain is missing or negative, or the sum is zero.',
    'mask_profiles': 'Mean similarity; DIMSIM uses negative DIMSIM distance; cosine systems use 1 - distance.',
    'residual': 'Distance reduction relative to the mask mean = mean_distance(mask) - pair_distance = pair_similarity - mean_similarity(mask). Positive means closer than the mask mean, not improvement after training.',
    'units': 'Absolute DIMSIM gains and cosine geometry gains have different units and must not be compared directly.',
    'aggregation': 'Mean and sample SD of seedwise values; deterministic references have no training-seed SD. Missing values are not zero.',
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def pinned_bundle(root, pin, kind):
    if (not isinstance(pin, str) or len(pin) != 64
            or any(c not in '0123456789abcdef' for c in pin)):
        raise ValueError('A lowercase manifest SHA256 pin is required')
    if sha256_file(Path(root) / 'manifest.json') != pin:
        raise ValueError(f'Manifest pin mismatch: {root}')
    return validate_bundle(root, kind)


def read_table(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f'Invalid CSV schema: {path}')
        rows = list(reader)
        if any(None in row or any(v is None for v in row.values()) for row in rows):
            raise ValueError(f'Malformed CSV row: {path}')
        return rows


def number(value):
    if value in (None, ''):
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('Nonfinite table value')
    return result


def canonical_support(value):
    if isinstance(value, dict):
        return {k: canonical_support(v) for k, v in value.items() if v is not None and v != ''}
    if isinstance(value, list):
        return [canonical_support(v) for v in value]
    if isinstance(value, str) and value and len(value) < 20:
        try:
            return number(value)
        except ValueError:
            pass
    return value


def agreement_records(tables, *, seed=None):
    """Keep the saved total Same mask metric alongside its disjoint strata."""
    from .geometry_summaries import agreement_records as primary_records
    rows = primary_records(tables, seed=seed)
    for row in tables.get('same_mask_breakdown', []):
        if row['scope'] == 'Same mask':
            rows.append(dict(seed=seed, system=row['system'], metric='Same mask', value=row['agreement'],
                comparisons=row['comparisons'], reference_ties=row['dimsim_ties'], model_ties=row.get('model_ties')))
    return rows


def component_gains(distances, components):
    """Average within masks first, then give the three transitions equal weight."""
    matrix = np.asarray(distances, dtype=float)
    masks = component_masks(components)
    upper = np.triu(np.ones(masks.shape, dtype=bool), k=1)
    means, support = {}, {}
    for mask in range(7):
        values = matrix[upper & (masks == mask)]
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('Component gains require finite nonnegative off-diagonal distances')
        support[f'{mask:03b}'] = len(values)
        means[mask] = float(values.mean()) if len(values) else None
    gains = {}
    for component, transitions in TRANSITIONS.items():
        gains[component] = (mean(means[a] - means[b] for a, b in transitions)
                            if all(means[a] is not None and means[b] is not None
                                   for a, b in transitions) else None)
    valid = all(v is not None and v >= 0 for v in gains.values())
    total = sum(gains.values()) if valid else None
    status = 'ok' if valid and total > 0 else 'missing_mask' if any(
        v is None for v in gains.values()) else 'negative_gain' if not valid else 'zero_sum'
    return [dict(component=c, gain=v, share=100*v/total if status == 'ok' else None,
                 share_status=status, support=support) for c, v in gains.items()]


def summarize(records):
    """Each record carries its own support and actual seed inventory."""
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[k] for k in ('architecture', 'protocol', 'system', 'product', 'metric'))].append(row)
    result = []
    for key, rows in sorted(groups.items()):
        if len({r['seed'] for r in rows}) != len(rows):
            raise ValueError(f'Duplicate seed observations: {key}')
        fixed = key[2] in FIXED
        values = [r['value'] for r in rows if r['value'] is not None]
        incomplete_shares = key[3] == 'component_gains' and key[4].endswith('/share') and len(values) != len(rows)
        # Fixed references can have different support-conditioned views. Keep
        # the seed views, but never interpret their variation as training SD.
        result.append(dict(zip(('architecture', 'protocol', 'system', 'product', 'metric'), key),
            mean=mean(values) if values and not incomplete_shares else None,
            sd=stdev(values) if len(values) > 1 and not fixed and not incomplete_shares else None,
            training_seeds=0 if fixed else len(values), available_views=len(values),
            aggregation_status='incomplete_shares' if incomplete_shares else 'ok' if values else 'missing',
            seeds=sorted(r['seed'] for r in rows), missing_seeds=sorted(r['seed'] for r in rows if r['value'] is None),
            support=[dict(seed=r['seed'], support=r['support'], provenance=r['provenance']) for r in rows]))
    return result


def merge_records(records):
    """Deduplicate only identical checkpoint, protocol, support and value records."""
    unique = {}
    for row in records:
        key = tuple(row[k] for k in ('architecture', 'protocol', 'system', 'seed', 'product', 'metric'))
        if key in unique:
            old = unique[key]
            fields = ('value', 'support', 'checkpoint', 'objective', 'lambda')
            if any(old[k] != row[k] for k in fields):
                raise ValueError(f'Conflicting geometry observations: {key}')
            old['provenance'] = sorted(set(old['provenance']) | set(row['provenance']))
        else:
            unique[key] = dict(row, provenance=list(row['provenance']))
    return [unique[key] for key in sorted(unique)]


def reconcile_products(products):
    """Detect conflicting source rows in products beyond headline metrics."""
    keys = {
        'mask_profiles': ('seed', 'system', 'mask'),
        'mask_summary': ('seed', 'system', 'includes_full_match'),
        'diagnostic_full_match': ('seed', 'system', 'pinyin', 'estimator'),
        'residuals_top50': ('seed', 'system', 'rank'),
        'shared_character_residual': ('seed', 'system', 'slice', 'mask'),
        'polyphony_summary': ('seed', 'system', 'slice', 'population'),
        'pairwise_spearman': ('seed', 'system'),
        'dimsim_agreement': ('seed', 'system', 'slice'),
        'same_mask_breakdown': ('seed', 'system', 'scope'),
    }
    for name, dimensions in keys.items():
        seen = {}
        for row in products.get(name, []):
            key = tuple(row[d] for d in dimensions)
            value = canonical_support({k: v for k, v in row.items() if k != 'source_manifest_sha256'})
            if key in seen and seen[key] != value:
                raise ValueError(f'Conflicting source product: {name}/{key}')
            seen[key] = value


def paired_contrasts(records, contrasts):
    """Subtract matched seed values before computing sample SD."""
    result, missing = [], []
    for architecture, before, after in contrasts:
        selected = [r for r in records if r['architecture'] == architecture and r['system'] in (before, after)]
        groups = defaultdict(dict)
        for row in selected:
            groups[row['protocol'], row['product'], row['metric'], row['seed']][row['system']] = row
        for (protocol, product, metric, seed), views in sorted(groups.items()):
            if set(views) != {before, after}:
                missing.append(dict(architecture=architecture, before=before, after=after,
                    protocol=protocol, product=product, metric=metric, seed=seed, reason='unmatched seed or protocol'))
                continue
            a, b = views[before], views[after]
            if a['support'] != b['support']:
                missing.append(dict(architecture=architecture, before=before, after=after,
                    protocol=protocol, product=product, metric=metric, seed=seed, reason='different support'))
                continue
            row = dict(a, system=f'{after} minus {before}', checkpoint=[a['checkpoint'], b['checkpoint']],
                       value=b['value']-a['value'] if a['value'] is not None and b['value'] is not None else None,
                       provenance=sorted(set(a['provenance'] + b['provenance'])))
            result.append(row)
    return result, missing


def compatibility_contract(identity, evaluation, inventory, encoder, metric_contract):
    """Exclude administrative pins while retaining scientific identities."""
    protocol = {k: identity[k] for k in ('tolerance', 'unknown_policy', 'population', 'full_match_policy')}
    protocol.update(inventory={k: inventory[k] for k in ('labels', 'components', 'full_match_labels')},
        evaluation={k: v for k, v in evaluation['identity'].items()
            if k not in ('experiment_manifest_sha256', 'evaluation_id', 'exclusion_source', 'exclusion_confirmation')},
        evaluation_artifacts={k: v for k, v in evaluation['artifacts'].items() if k != 'inventory.json'},
        metric_contract=metric_contract, encoder=encoder)
    return protocol


def _matrix_contract(root, manifest, inventory, seed):
    """Legacy system axes are authenticated by identity and seed view metadata."""
    identity = manifest['identity']
    systems = ['DIMSIM', *identity['models']]
    # write_view embeds the ordered system list. An unlabelled NPZ alone does
    # not prove the axes, even when its shape happens to match.
    name = f'views/seed-{seed}.js'
    if name not in manifest['artifacts']:
        raise ValueError(f'Missing {name}: cannot authenticate legacy matrix system axes')
    view = (root/name).read_text(encoding='utf-8')
    try:
        payload = json.loads(view[view.index('=')+1:].strip().rstrip(';'))
    except (ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f'Cannot read system-axis contract: {name}') from exc
    ordered_systems = list(dict.fromkeys(r['system'] for r in payload['tables']['pairwise_spearman']))
    if ordered_systems not in (systems, [*systems, BASELINE]):
        raise ValueError('Matrix system axes differ from seed-view table order')
    with np.load(root/f'data/seed-{seed}.npz', allow_pickle=False) as data:
        distances = data['distances'].copy()
        masks = data['masks'].copy()
        order = data['component_order'].copy()
    labels, components = inventory['labels'], inventory['components']
    from ..pinyin import parse_components
    parsed = [parse_components(label) for label in labels]
    if components != [[p.initial, p.final, p.tone] for p in parsed]:
        raise ValueError('Label order/components disagree with the canonical parser')
    n = len(labels)
    if (len(set(labels)) != n or len(components) != n or distances.shape != (len(systems), n, n)
            or not np.array_equal(masks, component_masks(components))):
        raise ValueError('Matrix shape/order/components differ from inventory')
    expected_order = sorted(range(n), key=lambda i: (tuple(components[i]), labels[i]))
    if order.tolist() != expected_order or len(payload['distance']) != len(systems):
        raise ValueError('Seed-view reading order differs from inventory')
    for matrix, encoded in zip(distances, payload['distance'], strict=True):
        decoded = np.frombuffer(base64.b64decode(encoded, validate=True), dtype='<f4')
        expected = matrix[np.ix_(order, order)].astype('<f4').ravel()
        if not np.array_equal(decoded, expected, equal_nan=True):
            raise ValueError('Saved matrix axes do not reproduce the authenticated seed view')
    off = ~np.eye(n, dtype=bool)
    if (not np.isfinite(distances[:, off]).all() or (distances[:, off] < 0).any()
            or not np.array_equal(distances, distances.transpose(0, 2, 1), equal_nan=True)):
        raise ValueError('Incomplete, asymmetric or invalid saved distance matrices')
    full = np.array([label in inventory['full_match_labels'] for label in labels])
    diagonal = distances.diagonal(axis1=1, axis2=2)
    if np.any(diagonal[0]) or not np.all(np.isfinite(diagonal[1:]) == full):
        raise ValueError('Saved matrices disagree with Full Match availability')
    return systems, distances


def load_encoder(spec, base):
    """Verify all input bytes before interpreting saved numerical products."""
    root = (base/spec['path']).resolve()
    manifest = pinned_bundle(root, spec['manifest_sha256'], 'encoder_geometry_report')
    identity = manifest['identity']
    if (not identity.get('models') or len(set(identity['models'])) != len(identity['models'])
            or not identity.get('seeds') or len(set(identity['seeds'])) != len(identity['seeds'])
            or any(type(seed) is not int for seed in identity['seeds'])
            or number(identity['tolerance']) is None or identity['tolerance'] < 0):
        raise ValueError('Invalid report models, seeds or tolerance')
    if read_json(root/'config.json') != identity:
        raise ValueError('Report config differs from manifest identity')
    dependencies = {}
    for key, kind in (('evaluation', 'syllable_geometry_evaluation'), ('experiment', 'character_experiment')):
        location = (base/spec[key]).resolve()
        dependencies[key] = pinned_bundle(location, identity['inputs'][key], kind)
    evaluation = dependencies['evaluation']
    experiment = dependencies['experiment']
    architecture = experiment['identity']['config']['architecture']['encoder']['type']
    if architecture not in ('bert', 'char_bilstm'):
        raise ValueError('Unsupported geometry architecture')
    if evaluation['identity']['experiment_manifest_sha256'] != identity['inputs']['experiment']:
        raise ValueError('Evaluation/experiment identity mismatch')
    inventory = read_json(root/'data/inventory.json')
    # Scientific fields, not experiment/source IDs, determine compatibility.
    protocol = compatibility_contract(identity, evaluation, inventory,
        experiment['identity']['config']['architecture']['encoder'], spec['metric_contract'])
    from .reference_geometry import _read_reference
    labels, components, reference, _ = _read_reference(base/spec['evaluation'], identity['inputs']['evaluation'])
    if (any(label not in labels for label in inventory['labels'])
            or inventory['components'] != [list(components[label]) for label in inventory['labels']]
            or len(set(inventory['full_match_labels'])) != len(inventory['full_match_labels'])
            or set(inventory['full_match_labels']) - set(inventory['labels'])):
        raise ValueError('Report inventory/components differ from pinned evaluation')
    indices = [labels.index(label) for label in inventory['labels']]
    if spec['metric_contract'] != 'encoder-geometry-v1':
        raise ValueError('Unknown metric contract; supply an explicit source adapter')
    if identity['source_sha256'] not in SOURCE_ADAPTERS:
        raise ValueError('Unmapped report source: review metric definitions and add a source adapter')
    for model in identity['models']:
        for seed in identity['seeds']:
            checkpoint = identity['checkpoints'][model][str(seed)]
            inputs = read_json(base/spec['experiment']/f'seeds/{seed}/input_hashes.json')
            if (checkpoint['seed_input_hashes'] != inputs
                    or inputs['test'] != evaluation['identity']['test_ids_sha256']):
                raise ValueError('Checkpoint population differs from pinned evaluation/experiment')
            digest = checkpoint['checkpoint_sha256']
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('Invalid checkpoint SHA256')
    # A source pin is preserved, but differing source pins are not rejected:
    # supported adapters below validate masks, axes and scientific fields.
    protocol_id = content_hash(protocol)
    return dict(root=root, manifest=manifest, identity=identity, inventory=inventory,
                architecture=architecture, protocol=protocol_id, contract=protocol,
                experiment=experiment, experiment_root=(base/spec['experiment']).resolve(), evaluation=evaluation, spec=spec,
                reference=reference[np.ix_(indices, indices)])


def encoder_records(bundle, *, recover_human=True, fixed_cache=None):
    from ..evaluation.reference_geometry import evaluate_geometry
    from .human_agreement import POLICY as HUMAN_POLICY, evaluate as evaluate_human
    b = bundle
    root, identity = b['root'], b['identity']
    inventory = b['inventory']
    records, products, missing = [], defaultdict(list), []
    pin = b['spec']['manifest_sha256']
    fixed_cache = {} if fixed_cache is None else fixed_cache
    polyphony_plan = read_json(root/'data/polyphony.json') if 'data/polyphony.json' in b['manifest']['artifacts'] else None
    occurrence_plan_hashes = {}

    def add(system, seed, product, metric, value, support):
        checkpoint = identity['checkpoints'].get(system, {}).get(str(seed))
        if system in identity['models'] and checkpoint is None:
            raise ValueError(f'Missing checkpoint identity: {system}/{seed}')
        objective, weight = parse_model_id(system) if system not in FIXED else (system, None)
        # Seed input hashes authenticate test/vocabulary identity for paired work.
        seed_inputs = {content_hash(v[str(seed)]['seed_input_hashes']) for v in identity['checkpoints'].values()}
        if len(seed_inputs) != 1:
            raise ValueError('Systems have different seed input populations')
        support = dict(details=canonical_support(support), seed_input_hash=next(iter(seed_inputs)),
                       policy=identity.get('polyphony_policy') if product == 'polyphony_summary' or (product == 'properties' and metric == 'Polyphony')
                       else HUMAN_POLICY if product == 'human_agreement' else None)
        if product == 'polyphony_summary' or (product == 'properties' and metric == 'Polyphony'):
            if seed not in occurrence_plan_hashes:
                occurrence_plan_hashes[seed] = (content_hash(dict(plan=polyphony_plan['plan'],
                    occurrences=polyphony_plan['occurrence_plans'][polyphony_plan['seed_occurrence_plan'][str(seed)]]))
                    if polyphony_plan is not None else dict(unverified_plan_source=pin))
            support['occurrence_plan'] = occurrence_plan_hashes[seed]
        if product == 'properties' and metric == 'Homophony':
            by_seed = [{r['pinyin'] for r in products.get('diagnostic_full_match', [])
                if r['system'] == system and int(r['seed']) == s and r['estimator'] == 'different_characters'
                and int(r['occurrences']) > 10 and int(r['characters']) >= 3} for s in identity['seeds']]
            support['core_readings'] = sorted(set.intersection(*by_seed))
        records.append(dict(architecture=b['architecture'], protocol=b['protocol'],
            system=system, objective=objective, **{'lambda': weight}, seed=seed,
            checkpoint=checkpoint, product=product, metric=metric, value=number(value),
            support=support, provenance=[pin]))

    # Preserve every original seedwise product, including residuals, Full Match,
    # shared-character and polyphony. Never import across-seed means as data.
    for name in b['manifest']['artifacts']:
        if (name.startswith('tables/') and name.endswith('.csv') and '_across_seeds' not in name
                and Path(name).stem not in ('agreement_summary', 'representation_properties')):
            products[Path(name).stem].extend(dict(row, source_manifest_sha256=pin)
                                            for row in read_table(root/name))
    for seed in identity['seeds']:
        print(f"Reading {root.name}, seed {seed}", flush=True)
        systems, distances = _matrix_contract(root, b['manifest'], inventory, seed)
        if not np.array_equal(distances[0], b['reference']):
            raise ValueError('Saved DIMSIM matrix/order differs from pinned evaluation')
        masks = component_masks(inventory['components'])
        baseline = sum((masks & bit) == 0 for bit in (4, 2, 1)).astype(float)
        unavailable = [i for i, label in enumerate(inventory['labels']) if label not in inventory['full_match_labels']]
        baseline[unavailable, unavailable] = np.nan
        saved_baseline = {name: [r for r in products.get(name, [])
            if r.get('system') == BASELINE and str(r.get('seed')) == str(seed)]
            for name in ('dimsim_agreement', 'same_mask_breakdown', 'pairwise_spearman')}
        if all(saved_baseline.values()):
            tables = saved_baseline
            # A baseline imported from the sealed producer must use exactly
            # the reference support; model tie counts are outcomes, not support.
            refs = {r['metric']: r for r in agreement_records({name: [r for r in products.get(name, [])
                if r.get('system') == 'DIMSIM' and str(r.get('seed')) == str(seed)]
                for name in saved_baseline}, seed=seed)}
            for r in agreement_records(tables, seed=seed):
                ref = refs[r['metric']]
                for field in ('comparisons', 'reference_ties'):
                    if number(r[field]) != number(ref[field]):
                        raise ValueError('Saved mismatch baseline differs from reference support')
        else:
            cache_key = ('baseline', b['protocol'])
            if cache_key not in fixed_cache:
                fixed_cache[cache_key], _ = evaluate_geometry(inventory['labels'], inventory['components'],
                    np.stack([distances[0], baseline]), systems=('DIMSIM', BASELINE),
                    tolerance=identity['tolerance'], contextual=True)
            tables = fixed_cache[cache_key]
        # The baseline uses precisely the primary inventory and Full Match support.
        for row in agreement_records(tables, seed=seed):
            if row['system'] == BASELINE:
                add(BASELINE, seed, 'agreement', row['metric'], row['value'],
                    {k: v for k, v in row.items() if k not in ('system', 'seed', 'metric', 'value', 'model_ties')})
        for system, matrix in zip(systems, distances, strict=True):
            for gain in component_gains(matrix, inventory['components']):
                for field in ('gain', 'share'):
                    add(system, seed, 'component_gains', gain['component']+'/'+field, gain[field],
                        dict(masks=gain['support'], share_status=gain['share_status']) if field == 'share' else gain['support'])
                products['component_gains_seedwise'].append(dict(seed=seed, system=system, **gain,
                    source_manifest_sha256=pin))
        # Reconstruct absent summaries from saved per-seed scientific tables.
        per_seed = {name: [r for r in rows if str(r.get('seed')) == str(seed)
                          and r.get('system') in systems] for name, rows in products.items()}
        for name, fields in (('pairwise_spearman', ('pairs', 'spearman')),
                             ('dimsim_agreement', ('slice', 'agreement', 'comparisons', 'dimsim_ties')),
                             ('same_mask_breakdown', ('scope', 'agreement', 'comparisons', 'dimsim_ties'))):
            if name not in per_seed or any(not set(fields) <= set(r) for r in per_seed[name]):
                raise ValueError(f'Missing or unsupported tables/{name}.csv for seed {seed}')
            if set(r['system'] for r in per_seed[name]) != set(systems):
                raise ValueError(f'Incomplete system support in {name} for seed {seed}')
        for row in agreement_records(per_seed, seed=seed):
            add(row['system'], seed, 'agreement', row['metric'], row['value'],
                {k: number(v) for k, v in row.items() if k not in ('system', 'seed', 'metric', 'value', 'model_ties')})
        for table, dimensions, metrics in (
            ('mask_profiles', ('mask',), ('mean_similarity',)),
            ('mask_summary', ('includes_full_match',), ('r_squared',)),
            ('shared_character_residual', ('slice', 'mask'), ('delta', 'mean_shared', 'mean_control_weighted')),
            ('polyphony_summary', ('slice', 'population'), ('score', 'delta', 'within_distance', 'cross_distance')),
        ):
            for row in per_seed.get(table, []):
                for field in metrics:
                    if field in row:
                        support = {k: v for k, v in row.items() if k not in (*dimensions, *metrics,
                            'win_rate', 'tie_rate', 'loss_rate',
                            'seed', 'system', 'source_manifest_sha256')}
                        add(row['system'], seed, table, '/'.join([*(row[d] for d in dimensions), field]),
                            row[field], support)
        human_path = root/'human-agreement/metrics.csv'
        derived_human = root/'human-agreement-derived'
        derived_pin = None
        if not human_path.is_file() and derived_human.is_dir():
            derived_manifest = validate_bundle(derived_human, 'encoder_geometry_human_agreement')
            derived_identity = derived_manifest['identity']
            if (derived_identity['source_manifest_sha256'] != pin
                    or derived_identity['policy'] != HUMAN_POLICY
                    or derived_identity['tolerance'] != identity['tolerance']):
                raise ValueError('Derived human agreement policy or source mismatch')
            human_path = derived_human/'metrics.csv'
            derived_pin = sha256_file(derived_human/'manifest.json')
        if human_path.is_file():
            declared = identity.get('human_agreement')
            if derived_pin is None and declared != dict(HUMAN_POLICY, tolerance=identity['tolerance']):
                raise ValueError('Human agreement methodology differs from the canonical policy')
            human = [r for r in read_table(human_path) if int(r['seed']) == seed]
        elif recover_human:
            human, pairs = evaluate_human(inventory['labels'], distances, systems,
                seed=seed, tolerance=identity['tolerance'])
            products['human_pairs'].extend(dict(r, source_manifest_sha256=pin) for r in pairs)
        else:
            human = []
            missing.append(dict(product='human agreement', seed=seed,
                reason='Enable recover_human to evaluate saved matrices using the canonical ratings source'))
        for row in human:
            add(row['system'], seed, 'human_agreement', row['sample']+'/'+row['metric'], row['value'],
                {k: v for k, v in row.items() if k not in ('system', 'seed', 'metric', 'value', 'system_ties')})
            if derived_pin is not None:
                records[-1]['provenance'].append(derived_pin)
        products['human_metrics'].extend(dict(r, source_manifest_sha256=pin) for r in human)
    # Saved acoustic targets and representation properties retain their support.
    for name, product in (('agreement_summary_seedwise', 'agreement'),
                          ('representation_properties_seedwise', 'properties')):
        path = root/f'tables/{name}.csv'
        if path.is_file():
            for row in read_table(path):
                if product == 'agreement' and row['system'] != 'Acoustic targets':
                    continue
                add(row['system'], int(row['seed']), product, row['metric'], row['value'],
                    {k: v for k, v in row.items() if k not in ('system', 'seed', 'metric', 'value', 'model_ties')})
        elif product == 'properties':
            full = products.get('diagnostic_full_match', [])
            polyphony = products.get('polyphony_summary', [])
            for model in identity['models']:
                by_seed = {seed: {r['pinyin']: r for r in full if r['system'] == model
                    and int(r['seed']) == seed and r['estimator'] == 'different_characters'
                    and int(r['occurrences']) > 10 and int(r['characters']) >= 3}
                    for seed in identity['seeds']}
                core = set.intersection(*(set(rows) for rows in by_seed.values()))
                for seed in identity['seeds']:
                    valid = [r for p, r in by_seed[seed].items() if p in core and int(r['candidates']) > 0]
                    support = dict(readings=len(valid), core_readings=len(core),
                        comparisons=sum(int(r['candidates']) for r in valid))
                    value = mean((int(r['wins']) + .5*int(r['ties']))/int(r['candidates']) for r in valid) if valid else None
                    if full:
                        add(model, seed, 'properties', 'Homophony', value, support)
                    main = [r for r in polyphony if r['system'] == model and int(r['seed']) == seed
                            and r['slice'] == 'main' and r['population'] == 'main']
                    if len(main) == 1:
                        add(model, seed, 'properties', 'Polyphony', main[0]['score'],
                            dict(characters=int(main[0]['characters']), pairs=int(main[0]['pairs'])))
                    else:
                        missing.append(dict(product='Polyphony', system=model, seed=seed,
                            reason='Missing occurrence-level polyphony summary; syllable matrices do not retain character/occurrence geometry'))
        elif 'experiment_root' in b:
            from .geometry_summaries import acoustic_control_source, matched_acoustic
            cache_key = ('acoustic', b['protocol'], b['experiment']['artifacts']['targets.npy'])
            if cache_key not in fixed_cache:
                print(f"Evaluating acoustic control: {root.name}", flush=True)
                matrix, _ = acoustic_control_source(b['experiment_root'], b['experiment'], None, None, inventory['labels'])
                full = [p in inventory['full_match_labels'] for p in inventory['labels']]
                fixed_cache[cache_key] = matched_acoustic(inventory['labels'], inventory['components'], b['reference'],
                                           matrix, full, identity['tolerance'])
            acoustic = fixed_cache[cache_key]
            for seed in identity['seeds']:
                for row in acoustic:
                    add(row['system'], seed, 'agreement', row['metric'], row['value'],
                        {k: v for k, v in row.items() if k not in ('system', 'seed', 'metric', 'value', 'model_ties')})
        else:
            missing.append(dict(product=product, reason=f'Missing tables/{name}.csv and pinned supervision targets; cannot reconstruct acoustic control'))
    # These are disjoint seedwise comparison strata, not aggregated means.
    # Their support-weighted sum reconstructs the missing fixed-control total.
    for seed in identity['seeds']:
        acoustic = {r['metric']: r for r in records if r['system'] == 'Acoustic targets'
                    and r['product'] == 'agreement' and r['seed'] == seed}
        if 'Same mask' not in acoustic and {'Same mask: 000', 'Same mask: Others'} <= acoustic.keys():
            parts = [acoustic[m] for m in ('Same mask: 000', 'Same mask: Others')]
            counts = [r['support']['details']['comparisons'] for r in parts]
            count = sum(counts)
            value = (sum(r['value']*n for r, n in zip(parts, counts)) / count
                     if count and all(r['value'] is not None for r in parts) else None)
            add('Acoustic targets', seed, 'agreement', 'Same mask', value,
                dict(comparisons=count, reference_ties=sum(r['support']['details']['reference_ties'] for r in parts)))
    return records, products, missing


def reference_records(spec, base, *, recover_human=True):
    """Reference systems and mismatch count on exactly the saved inventory."""
    from ..evaluation.reference_geometry import evaluate_geometry
    from .human_agreement import evaluate as evaluate_human
    root = (base/spec['path']).resolve()
    manifest = pinned_bundle(root, spec['manifest_sha256'], 'workflow_result')
    if manifest['identity']['workflow']['workflow'] != 'reference-geometry':
        raise ValueError('Expected a sealed reference-geometry workflow result')
    config = read_json(root/'config.json')
    if config['inputs'] != manifest['identity']['input_pins']:
        raise ValueError('Reference input pins differ from manifest')
    evaluation = pinned_bundle(base/spec['evaluation'], config['inputs']['evaluation_root'],
                               'syllable_geometry_evaluation')
    inventory = read_json(root/'data/inventory.json')
    from .reference_geometry import _read_reference
    labels, components, reference, _ = _read_reference(base/spec['evaluation'], config['inputs']['evaluation_root'])
    if (any(label not in labels for label in inventory['labels'])
            or inventory['components'] != [list(components[label]) for label in inventory['labels']]):
        raise ValueError('Reference inventory/components differ from pinned evaluation')
    indices = [labels.index(label) for label in inventory['labels']]
    with np.load(root/'data/distances.npz', allow_pickle=False) as archive:
        matrices = archive['distances'].copy()
        if archive['systems'].tolist() != config['systems']:
            raise ValueError('Reference matrix system order differs from config')
    if not np.array_equal(matrices[0], reference[np.ix_(indices, indices)]):
        raise ValueError('Reference DIMSIM matrix differs from pinned evaluation/order')
    systems = [*config['systems'], BASELINE]
    if systems[:-1] != ['DIMSIM', 'Wav2vec2 base', 'Wav2vec2 zh-cn']:
        raise ValueError('Unsupported reference matrix axes')
    masks = component_masks(inventory['components'])
    baseline = sum((masks & bit) == 0 for bit in (4, 2, 1)).astype(float)
    matrices = np.concatenate([matrices, baseline[None]])
    tables, maps = evaluate_geometry(inventory['labels'], inventory['components'], matrices,
                                    systems=systems, tolerance=config['tolerance'])
    protocol = content_hash(dict(inventory=inventory, evaluation=evaluation['identity'], config=config))
    records = []

    def add(system, product, metric, value, support):
        records.append(dict(architecture='reference', protocol=protocol, system=system,
            objective=system, **{'lambda': None}, seed=0, checkpoint=None, product=product,
            metric=metric, value=number(value), support=canonical_support(support),
            provenance=[spec['manifest_sha256']]))

    for row in agreement_records(tables, seed=0):
        add(row['system'], 'agreement', row['metric'], row['value'],
            {k: v for k, v in row.items() if k not in ('system', 'seed', 'metric', 'value', 'model_ties')})
    gains = []
    for system, matrix in zip(systems, matrices, strict=True):
        for gain in component_gains(matrix, inventory['components']):
            gains.append(dict(system=system, seed=0, **gain))
            for field in ('gain', 'share'):
                add(system, 'component_gains', gain['component']+'/'+field, gain[field], gain['support'])
    tables['component_gains_seedwise'] = gains
    if recover_human:
        human, pairs = evaluate_human(inventory['labels'], matrices, systems, seed=0, tolerance=config['tolerance'])
        tables['human_metrics'], tables['human_pairs'] = human, pairs
        for row in human:
            add(row['system'], 'human_agreement', row['sample']+'/'+row['metric'], row['value'],
                {k: v for k, v in row.items() if k not in ('system', 'seed', 'metric', 'value', 'system_ties')})
    return records, dict(spec=spec, config=dict(config, systems=systems), inventory=inventory,
                         distances=matrices, maps=maps, tables=tables, protocol=protocol)


def build(config_path, output):
    """Future explicit publication entry point; existing destinations are refused."""
    from ..visualization.geometry_unification import publish
    config_path = Path(config_path).resolve()
    config = read_json(config_path)
    from ..visualization.labels import validate_figure_layout
    validate_figure_layout(config.get('figure_layout', {}))
    base = (config_path.parent/config['base']).resolve()
    if config.get('schema_version') != 1 or not config.get('inputs'):
        raise ValueError('An explicit nonempty input list is required')
    bundles = []
    for spec in config['inputs']:
        print(f"Validating {spec['path']}", flush=True)
        bundles.append(load_encoder(spec, base))
    target = Path(output).resolve()
    for b in bundles:
        for root in (b['root'], (base/b['spec']['evaluation']).resolve(), (base/b['spec']['experiment']).resolve()):
            if target.is_relative_to(root) or root.is_relative_to(target):
                raise ValueError('Output must be separate from input bundles')
    records, products, missing, protocols = [], defaultdict(lambda: defaultdict(list)), [], {}
    fixed_cache = {}
    # Existing canonical acoustic summaries are reusable fixed-source results.
    # Preserve their target-byte identity and verify repeated seed views agree.
    for b in bundles:
        path = b['root']/'tables/agreement_summary_seedwise.csv'
        if path.is_file():
            by_metric = {}
            for row in read_table(path):
                if row['system'] != 'Acoustic targets':
                    continue
                value = {k: v for k, v in row.items() if k != 'seed'}
                metric = row['metric']
                if metric in by_metric and by_metric[metric] != value:
                    raise ValueError('Acoustic fixed-source seed views disagree')
                by_metric[metric] = value
            if by_metric:
                key = ('acoustic', b['protocol'], b['experiment']['artifacts']['targets.npy'])
                rows = list(by_metric.values())
                if key in fixed_cache and fixed_cache[key] != rows:
                    raise ValueError('Acoustic fixed-source summaries disagree across reports')
                fixed_cache[key] = rows
    for b in bundles:
        rows, saved, absent = encoder_records(b, recover_human=config.get('recover_human', True), fixed_cache=fixed_cache)
        records.extend(rows)
        panel = b['architecture'] + '-' + b['protocol'][:12]
        protocols[panel] = dict(architecture=b['architecture'], protocol=b['protocol'], contract=b['contract'])
        for name, data in saved.items():
            products[panel][name].extend(data)
        missing.extend(dict(panel=panel, source_manifest_sha256=b['spec']['manifest_sha256'], **entry) for entry in absent)
    for saved in products.values():
        reconcile_products(saved)
    references = []
    for spec in config.get('references', []):
        ref_root = (base/spec['path']).resolve()
        if target.is_relative_to(ref_root) or ref_root.is_relative_to(target):
            raise ValueError('Output must be separate from reference inputs')
        rows, payload = reference_records(spec, base, recover_human=config.get('recover_human', True))
        records.extend(rows)
        references.append(payload)
    records = merge_records(records)
    paired, unmatched = paired_contrasts(records, config.get('contrasts', []))
    summary = summarize(records)
    identity = dict(config=config, resolved_base=str(base), config_sha256=sha256_file(config_path), definitions=DEFINITIONS,
                    protocols=protocols, inputs=[b['spec'] for b in bundles])
    package = Path(__file__).resolve().parent.parent
    identity['implementation_sha256'] = {name: sha256_file(package/name) for name in (
        'research/geometry_unification.py', 'research/human_agreement.py', 'research/geometry_summaries.py',
        'evaluation/reference_geometry.py', 'visualization/geometry_unification.py',
        'visualization/inputs.py', 'visualization/labels.py', 'visualization/pipeline.py',
        'visualization/atomic.py', 'visualization/style.toml', 'visualization/registry.toml')}
    with staging_directory(target) as stage:
        publish(stage, records, summary, paired, summarize(paired), products, missing + unmatched, identity, references, bundles)
        seal_bundle(stage, 'unified_encoder_geometry_report', identity)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    build(args.config, args.output)


if __name__ == '__main__':
    main()
