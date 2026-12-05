"""Prepared contracts for report unification; execution requires authorization."""
import base64
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from statistics import stdev
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from phonetics.artifacts import sha256_file, write_json
from phonetics.bundles import seal_bundle
from phonetics.evaluation.reference_geometry import component_masks, evaluate_geometry
from phonetics.research.geometry_unification import (
    BASELINE, FIXED, _matrix_contract, canonical_support, compatibility_contract, component_gains, encoder_records,
    merge_records, paired_contrasts, pinned_bundle, reconcile_products, summarize,
)
from phonetics.visualization.inputs import InputWarnings, summarize_seedwise
from phonetics.visualization.labels import radar_requests


def observation(system='syllable', seed=0, value=1., **changes):
    row = dict(architecture='bert', protocol='same-population', system=system,
        seed=seed, product='agreement', metric='Spearman', value=value,
        objective=system, **{'lambda': None}, checkpoint={'sha256': system+str(seed)},
        support={'pairs': ['a/b', 'a/c'], 'occurrences': 'identical'}, provenance=['source-a'])
    row.update(changes)
    return row


def matrix_fixture(root):
    components = list(product(('b', 'p'), ('a', 'u'), ('1', '2')))
    labels = [''.join(c) for c in components]
    masks = component_masks(components)
    distances = np.stack([sum((masks & bit) == 0 for bit in (4, 2, 1)).astype(float)]*3)
    order = sorted(range(len(labels)), key=lambda i: (components[i], labels[i]))
    systems = ['DIMSIM', 'pretrained-bert', 'syllable-acoustic-lambda-1']
    inventory = dict(labels=labels, components=[list(c) for c in components], full_match_labels=labels)
    (root/'data').mkdir()
    (root/'views').mkdir()
    np.savez_compressed(root/'data/seed-0.npz', distances=distances, masks=masks, component_order=order)
    payload = dict(distance=[base64.b64encode(m[np.ix_(order, order)].astype('<f4').tobytes()).decode()
                             for m in distances],
                   tables={'pairwise_spearman': [dict(system=s) for s in [*systems, BASELINE]]})
    (root/'views/seed-0.js').write_text('window.encoderViews["seed-0"]='+json.dumps(payload)+';', encoding='utf-8')
    manifest = dict(identity={'models': systems[1:]}, artifacts={'views/seed-0.js': 'verified-by-loader'})
    return inventory, manifest, distances


class UnificationTests(unittest.TestCase):
    def test_blank_optional_support_columns_equal_absent_columns(self):
        self.assertEqual(canonical_support(dict(pairs='17', characters='3', comparisons='', readings=None)),
                         canonical_support(dict(pairs=17, characters=3)))
        self.assertNotEqual(canonical_support(dict(pairs='0')), canonical_support(dict(pairs='')))
    def test_compatibility_uses_scientific_fields_not_administrative_pins(self):
        identity = dict(tolerance=1e-12, unknown_policy='exclude_target_position',
            population='common_primary_syllables_across_seeds', full_match_policy='two_occurrences',
            source_sha256='source-a', inputs={'experiment': 'a'}, seeds=[0, 1, 2])
        inventory = dict(labels=['ba1', 'pa1'], components=[['b', 'a', '1'], ['p', 'a', '1']],
                         full_match_labels=['ba1', 'pa1'])
        evaluation = dict(identity=dict(experiment_manifest_sha256='a', test_ids_sha256='test',
            parser_provenance={'version': 1}, metric={'distance': 'DIMSIM'}),
            artifacts={'occurrences.jsonl': 'occurrences', 'pairs/syllable.jsonl': 'pairs'})
        contract = compatibility_contract(identity, evaluation, inventory, {'type': 'bert'}, 'encoder-geometry-v1')
        other = dict(identity, source_sha256='source-b', inputs={'experiment': 'b'}, seeds=[0, 1, 2, 3, 4])
        other_evaluation = deepcopy(evaluation)
        other_evaluation['identity']['experiment_manifest_sha256'] = 'b'
        self.assertEqual(contract, compatibility_contract(other, other_evaluation, inventory,
                                                         {'type': 'bert'}, 'encoder-geometry-v1'))
        reordered = deepcopy(inventory)
        reordered['labels'].reverse()
        for changed_identity, changed_evaluation, changed_inventory in (
            (dict(identity, tolerance=1e-6), evaluation, inventory),
            (identity, evaluation, reordered),
            (identity, dict(evaluation, artifacts={'occurrences.jsonl': 'other'}), inventory),
        ):
            self.assertNotEqual(contract, compatibility_contract(changed_identity, changed_evaluation,
                changed_inventory, {'type': 'bert'}, 'encoder-geometry-v1'))

    def test_disjoint_modes_and_unequal_seed_counts(self):
        rows = [observation('syllable', s, s) for s in range(3)]
        rows += [observation('acoustic', s, s) for s in range(5)]
        result = {r['system']: r for r in summarize(merge_records(rows))}
        self.assertEqual(result['syllable']['training_seeds'], 3)
        self.assertEqual(result['acoustic']['training_seeds'], 5)
        self.assertEqual(result['acoustic']['sd'], stdev(range(5)))

    def test_identical_duplicates_preserve_both_provenances(self):
        a = observation()
        b = dict(a, provenance=['source-b'])
        result = merge_records([a, b])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['provenance'], ['source-a', 'source-b'])
        for field, value in [('value', 2.), ('checkpoint', {'sha256': 'other'}),
                             ('support', {'pairs': ['a/b']})]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'Conflicting'):
                merge_records([a, dict(b, **{field: value})])

    def test_paired_sd_is_sd_of_differences_and_unmatched_seeds_are_reported(self):
        before = [observation('syllable', s, v) for s, v in enumerate([1., 2., 3.])]
        after = [observation('acoustic', s, v) for s, v in enumerate([2., 3., 6., 100.])]
        rows, missing = paired_contrasts(before+after, [('bert', 'syllable', 'acoustic')])
        summary = summarize(rows)[0]
        self.assertEqual(summary['sd'], stdev([1., 1., 3.]))
        self.assertEqual(summary['training_seeds'], 3)
        self.assertEqual(missing[0]['seed'], 3)
        self.assertNotEqual(summary['sd'], stdev([2., 3., 6.])-stdev([1., 2., 3.]))

    def test_different_protocol_or_support_cannot_pair(self):
        a = observation('syllable')
        for changes in ({'protocol': 'different-order'}, {'support': {'pairs': ['a/b']}}):
            b = observation('acoustic', **changes)
            rows, missing = paired_contrasts([a, b], [('bert', 'syllable', 'acoustic')])
            self.assertEqual(rows, [])
            self.assertTrue(missing)

    def test_fixed_sources_and_missing_values_do_not_become_training_observations(self):
        for system in FIXED:
            rows = [observation(system, s, .5, checkpoint=None) for s in range(3)]
            result = summarize(rows)[0]
            self.assertIsNone(result['sd'])
            self.assertEqual(result['training_seeds'], 0)
        result = summarize([observation(seed=0, value=None), observation(seed=1, value=2.)])[0]
        self.assertEqual(result['mean'], 2.)
        self.assertEqual(result['missing_seeds'], [0])
        shares = summarize([observation(seed=s, value=v, product='component_gains', metric='Initial/share')
                            for s, v in enumerate([50., None, 40.])])[0]
        self.assertIsNone(shares['mean'])
        self.assertIsNone(shares['sd'])
        self.assertEqual(shares['aggregation_status'], 'incomplete_shares')

    def test_manifest_pin_and_artifact_integrity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'data.txt').write_text('original', encoding='utf-8')
            seal_bundle(root, 'encoder_geometry_report', {'models': ['syllable']})
            pin = sha256_file(root/'manifest.json')
            pinned_bundle(root, pin, 'encoder_geometry_report')
            with self.assertRaisesRegex(ValueError, 'pin mismatch'):
                pinned_bundle(root, '0'*64, 'encoder_geometry_report')
            (root/'data.txt').write_text('changed', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                pinned_bundle(root, pin, 'encoder_geometry_report')

    def test_legacy_matrix_axes_inventory_and_missing_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inventory, manifest, distances = matrix_fixture(root)
            systems, values = _matrix_contract(root, manifest, inventory, 0)
            self.assertEqual(systems, ['DIMSIM', 'pretrained-bert', 'syllable-acoustic-lambda-1'])
            np.testing.assert_array_equal(values, distances)
            changed = deepcopy(inventory)
            changed['labels'][0], changed['labels'][1] = changed['labels'][1], changed['labels'][0]
            with self.assertRaisesRegex(ValueError, 'order'):
                _matrix_contract(root, manifest, changed, 0)
            changed_manifest = deepcopy(manifest)
            changed_manifest['identity']['models'].reverse()
            with self.assertRaisesRegex(ValueError, 'axes'):
                _matrix_contract(root, changed_manifest, inventory, 0)
            with self.assertRaisesRegex(ValueError, 'cannot authenticate'):
                _matrix_contract(root, dict(manifest, artifacts={}), inventory, 0)

    def test_gains_equal_transition_weight_exclude_111_and_report_shares(self):
        components = list(product(('b', 'p', 'm'), ('a', 'u'), ('1', '2')))
        masks = component_masks(components)
        matrix = sum(weight*((masks & bit) == 0) for weight, bit in ((3, 4), (2, 2), (1, 1))).astype(float)
        np.fill_diagonal(matrix, 9999.)
        rows = component_gains(matrix, components)
        self.assertEqual([r['gain'] for r in rows], [3., 2., 1.])
        np.testing.assert_allclose([r['share'] for r in rows], [50., 100/3, 100/6])
        self.assertNotEqual(rows[0]['support']['001'], rows[0]['support']['100'])
        self.assertNotIn('111', rows[0]['support'])
        negative = component_gains(10-matrix, components)
        self.assertTrue(all(r['share'] is None and r['share_status'] == 'negative_gain' for r in negative))
        zero = component_gains(np.zeros_like(matrix), components)
        self.assertTrue(all(r['share'] is None and r['share_status'] == 'zero_sum' for r in zero))
        incomplete = component_gains(matrix[:2, :2], components[:2])
        self.assertTrue(all(r['share'] is None and r['share_status'] == 'missing_mask' for r in incomplete))

    def test_adding_mode_keeps_previous_results_and_panels_include_every_mode(self):
        old = [observation('syllable', s, s) for s in range(3)]
        result = summarize(merge_records(old+[observation('acoustic', s, 2*s) for s in range(5)]))
        self.assertEqual([r for r in result if r['system'] == 'syllable'], summarize(old))
        modes = ['syllable', 'components', 'acoustic', 'components-acoustic-lambda-3',
                 'syllable-acoustic-lambda-1', 'syllable-acoustic-lambda-10', 'new-mode']
        for architecture in ('bert', 'char_bilstm'):
            requests = radar_requests(architecture, modes)
            self.assertFalse(set(modes)-{m for r in requests for m in r['models']})
            if architecture == 'bert':
                self.assertTrue(all(len(r['models']) <= 4 for r in requests))

    def test_render_contract_accepts_per_mode_seed_inventories(self):
        rows = [dict(system=s, seed=seed, metric='rho', value=.5)
                for s, seeds in [('syllable', range(3)), ('acoustic', range(5))] for seed in seeds]
        result = summarize_seedwise(rows, ['syllable', 'acoustic'], ['rho'],
            {'syllable': [0, 1, 2], 'acoustic': [0, 1, 2, 3, 4]}, notices=InputWarnings(), context='fixture')
        self.assertEqual([r['training_seeds'] for r in result], [3, 5])

    def test_conflicts_in_full_match_products_are_not_silently_overwritten(self):
        row = dict(seed='0', system='syllable', pinyin='ba1', estimator='different_characters', distance='0.2')
        with self.assertRaisesRegex(ValueError, 'Conflicting source product'):
            reconcile_products({'diagnostic_full_match': [row, dict(row, distance='0.3')]})

    def test_restore_human_agreement_from_authenticated_legacy_matrices(self):
        from phonetics.visualization.geometry_summaries import write_csv
        from itertools import combinations
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inventory, manifest, distances = matrix_fixture(root)
            systems = ['DIMSIM', *manifest['identity']['models']]
            tables, _ = evaluate_geometry(inventory['labels'], inventory['components'],
                np.concatenate([distances, distances[:1]]),
                systems=[*systems, BASELINE], contextual=True, tolerance=1e-12)
            (root/'tables').mkdir()
            for name, rows in tables.items():
                path = f'tables/{name}.csv'
                write_csv(root/path, [dict(seed=0, **r) for r in rows])
                manifest['artifacts'][path] = 'verified-by-loader'
            checkpoints = {s: {'0': dict(checkpoint_sha256='a'*64, best_epoch=None if s == 'pretrained-bert' else 4,
                seed_input_hashes={'test': 'b'*64, 'vocabulary': 'c'*64})} for s in systems[1:]}
            identity = dict(models=systems[1:], seeds=[0], checkpoints=checkpoints, tolerance=1e-12)
            bundle = dict(root=root, manifest=manifest, identity=identity, inventory=inventory,
                architecture='bert', protocol='fixture', spec={'manifest_sha256': 'd'*64}, reference=distances[0])
            readings = dict(zip('一二三四五六七八', inventory['labels']))
            scores = {pair: float(i % 7 + 1) for i, pair in enumerate(combinations(sorted(readings), 2))}
            with patch('phonetics.research.human_agreement.load_source', return_value=(readings, scores, {})), \
                    patch('phonetics.evaluation.reference_geometry.evaluate_geometry',
                          side_effect=AssertionError('Saved baseline must not be re-evaluated')):
                rows, products, missing = encoder_records(bundle)
            human = [r for r in rows if r['product'] == 'human_agreement']
            self.assertEqual({r['system'] for r in human}, set(systems))
            self.assertTrue(all(r['support']['details']['pairs'] == 28 for r in human))
            self.assertTrue(products['human_pairs'])
            self.assertFalse((root/'human-agreement').exists())
            self.assertNotIn('human_component_gains', {r['product'] for r in rows})


if __name__ == '__main__':
    unittest.main()
