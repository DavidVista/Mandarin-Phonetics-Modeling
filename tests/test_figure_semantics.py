"""Numerical and presentation regressions for the shared figure semantics."""
import itertools
import unittest
import tempfile
import warnings

import numpy as np

from phonetics.evaluation.reference_geometry import evaluate_geometry
from phonetics.evaluation.same_mask import same_mask_records
from phonetics.visualization.atomic import _encoding
from phonetics.visualization.config import load_render_config
from phonetics.visualization.core import load_protocol
from phonetics.visualization.labels import radar_requests, system_label
from phonetics.visualization.inputs import ArtifactReader, InputWarnings, ReportSource
from phonetics.visualization.atomic import AtomicRenderer
from pathlib import Path


class FigureSemanticsTests(unittest.TestCase):
    def test_missing_model_warns_once_across_comparison_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            notices = InputWarnings()
            reader = ArtifactReader(root / 'inputs', 'geometry', notices)
            source = ReportSource('geometry', 'geometry', reader, {'models': ['alpha'], 'seeds': [0]})
            renderer = AtomicRenderer(load_protocol(), root / 'outputs', notices=notices)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                for kind in ('agreement-forest', 'agreement-radar'):
                    request = {'id': kind, 'kind': kind, 'models': ['unavailable']}
                    if kind == 'agreement-forest':request['metrics'] = ['spearman', 'controlled-match']
                    result = renderer.render(request, source, 'model')
                    self.assertFalse(result.paths)
            self.assertEqual(len(caught), 1)
            self.assertEqual(len(notices.messages), 1)

    def test_same_mask_reconstruction_matches_exhaustive_estimator(self):
        components = list(itertools.product('abc', 'xy', '12'))
        labels = [''.join(parts) for parts in components]
        n = len(labels)
        rng = np.random.default_rng(24)
        raw = rng.integers(0, 6, (3, n, n)) / 10
        upper = np.triu(raw, 1)
        distances = upper + upper.transpose(0, 2, 1)
        systems = ['DIMSIM', 'model-a', 'model-b']
        mapping = {'Same mask': 'same-mask', 'Same mask 000': 'same-mask-000', 'Same mask excluding 000': 'same-mask-others'}
        for tolerance in (0., 1e-12, .1):
            tables, _ = evaluate_geometry(labels, components, distances, systems=systems, tolerance=tolerance)
            actual = {(row['system'], row['metric']): row for row in same_mask_records(components, distances, systems, tolerance)}
            for expected in tables['same_mask_breakdown']:
                row = actual[expected['system'], mapping[expected['scope']]]
                for field in ('comparisons', 'wins', 'losses', 'model_ties'):
                    self.assertEqual(row[field], expected[field], (tolerance, field))
                self.assertEqual(row['value'], expected['agreement'])

    def test_labels_colors_lines_and_radar_requests(self):
        protocol = load_protocol()
        expected = {'syllable': ('Syll.', '#1f77b4'), 'components': ('Comp.', '#ff7f0e'),
                    'acoustic': ('Acoustic', '#2ca02c'), 'components-acoustic-lambda-1': ('C+A (λ = 1)', '#d62728'),
                    'components-acoustic-lambda-3': ('C+A (λ = 3)', '#9467bd'),
                    'components-acoustic-lambda-10': ('C+A (λ = 10)', '#8c564b'),
                    'syllable-acoustic-lambda-1': ('S+A (λ = 1)', '#e377c2'),
                    'pretrained-bert': ('Pretrained BERT', '#7f7f7f')}
        for model, (label, color) in expected.items():
            self.assertEqual(system_label(model), label)
            self.assertEqual(_encoding(model, protocol)[:3], (label, color, 'solid'))
        requests = radar_requests('bilstm', expected)
        self.assertEqual(len(requests), 4)
        self.assertEqual([request['models'] for request in requests[-2:]],
                         [['syllable', 'syllable-acoustic-lambda-1'], ['components', 'components-acoustic-lambda-1']])
        project = Path(__file__).parents[1]
        for name in ('figures.toml', 'figures.example.toml'):
            config = load_render_config(project / 'configs' / 'visualization' / name)
            selected = [request for request in config['figures'] if request['source'] in ('bilstm-geometry', 'encoder-geometry') and request['kind'] == 'agreement-radar']
            self.assertEqual([request['models'] for request in selected], [request['models'] for request in requests])


if __name__ == '__main__':
    unittest.main()
