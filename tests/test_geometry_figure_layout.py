"""Configuration-only layout checks; no figures or reports are generated."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from phonetics.visualization.atomic import RenderResult
from phonetics.visualization.labels import (
    configured_radars, ordered_property_models, radar_requests, validate_figure_layout,
)
from phonetics.visualization.pipeline import render_report_figures

CONFIG = Path(__file__).parents[1]/'configs/final-report/geometry-unification.json'


class FigureLayoutTests(unittest.TestCase):
    def setUp(self):
        self.layout = json.loads(CONFIG.read_text(encoding='utf-8'))['figure_layout']
        self.models = ['acoustic', 'components-acoustic-lambda-10', 'syllable-acoustic-lambda-10',
            'components', 'components-acoustic-lambda-1', 'syllable', 'syllable-acoustic-lambda-1',
            'components-acoustic-lambda-3', 'syllable-acoustic-lambda-0.5', 'pretrained-bert']

    def test_configured_orders_use_numeric_lambda_and_preserve_unlisted_modes(self):
        validate_figure_layout(self.layout)
        orders = self.layout['property_orders']
        self.assertEqual(ordered_property_models(self.models, orders['homophony']), [
            'syllable', 'syllable-acoustic-lambda-0.5', 'syllable-acoustic-lambda-1',
            'syllable-acoustic-lambda-10', 'components', 'components-acoustic-lambda-1',
            'components-acoustic-lambda-3', 'components-acoustic-lambda-10', 'acoustic', 'pretrained-bert'])
        self.assertEqual(ordered_property_models(self.models, orders['polyphony']), [
            'syllable', 'syllable-acoustic-lambda-10', 'syllable-acoustic-lambda-1',
            'syllable-acoustic-lambda-0.5', 'acoustic', 'components-acoustic-lambda-10',
            'components-acoustic-lambda-3', 'components-acoustic-lambda-1', 'components', 'pretrained-bert'])
        self.assertEqual(ordered_property_models(['syllable', 'acoustic'], orders['homophony']),
                         ['syllable', 'acoustic'])
        self.assertEqual(ordered_property_models(self.models, []), self.models)

    def test_only_requested_bert_radar_changes(self):
        comparisons = ['Acoustic targets', 'Component mismatch count', 'DIMSIM', *self.models]
        original = radar_requests('bert', comparisons)
        snapshot = deepcopy(original)
        result = configured_radars(original, 'bert', self.layout)
        self.assertEqual(result[0]['models'], ['Acoustic targets', 'acoustic', 'syllable', 'components'])
        self.assertEqual(result[1:], original[1:])
        self.assertEqual(original, snapshot)
        self.assertEqual(configured_radars(original, 'char_bilstm', self.layout), original)

    def test_invalid_layout_and_duplicate_models_fail(self):
        for value in (
            {'unexpected': {}},
            {'property_orders': {'homophony': ['syllable', 'syllable']}},
            {'property_orders': {'polyphony': [{'family': 'syllable-acoustic', 'lambda_order': 'lexical'}]}},
            {'radar_models': {'bert': {'agreement-radar-1': ['syllable', 'syllable']}}},
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_figure_layout(value)
        with self.assertRaisesRegex(ValueError, 'Unknown radar'):
            configured_radars([], 'bert', self.layout)

    def test_pipeline_forwards_per_metric_order_and_radar_selection_without_rendering(self):
        config = dict(models=self.models, seeds=[0, 1, 2], figure_layout=self.layout)
        with patch('phonetics.visualization.pipeline.ArtifactReader.json', return_value=config), \
                patch('phonetics.visualization.pipeline.AtomicRenderer'), \
                patch('phonetics.visualization.pipeline.load_protocol'), \
                patch('phonetics.visualization.pipeline.add_figure_links'), \
                patch('phonetics.visualization.pipeline._render', return_value=RenderResult()) as render:
            render_report_figures(Path('unused-layout-fixture'), 'geometry', 'bert',
                comparison_models=['Acoustic targets', 'Component mismatch count', 'DIMSIM', *self.models])
        requests = render.call_args.args[1]
        for metric in ('homophony', 'polyphony'):
            request = next(r for r in requests if r['kind'] == 'properties' and r['metrics'] == [metric])
            self.assertEqual(request['models'], ordered_property_models(
                self.models, self.layout['property_orders'][metric]))
            self.assertEqual(request['id'], 'properties')
        first = next(r for r in requests if r['id'] == 'agreement-radar-1')
        self.assertEqual(first['models'], ['Acoustic targets', 'acoustic', 'syllable', 'components'])


if __name__ == '__main__':
    unittest.main()
