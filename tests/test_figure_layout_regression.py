"""Regression cases for measured margins and one warning per missing metric."""
import json
from pathlib import Path
import tempfile
import unittest
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from phonetics.visualization.atomic import AtomicRenderer
from phonetics.visualization.core import atomic_layout, apply_style, fit_atomic_content, load_protocol
from phonetics.visualization.inputs import InputWarnings, MissingFigureInput, load_source


class FigureLayoutRegressionTests(unittest.TestCase):
    def test_small_share_export_and_missing_metric_warning(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'run'
            (run / 'seed-0').mkdir(parents=True)
            (run / 'manifest.json').write_text(json.dumps({
                'schema_version': 2, 'run_type': 'training_run', 'status': 'complete', 'model_id': 'components',
                'experiment_id': 'fixture', 'experiment_hashes': {'manifest.json': '0' * 64}, 'seeds': [0],
            }))
            (run / 'seed-0/history.json').write_text(json.dumps({'epochs': [
                {'epoch': i + 1, 'validation': {'invalid_if_rate': value}}
                for i, value in enumerate([.000123, .000127, .000125])]}))
            notices = InputWarnings()
            source = load_source({'id': 'training', 'kind': 'training', 'runs': {'components': str(run)}}, root, notices)
            protocol = load_protocol(style_overrides={'font_scale': 1.5})
            renderer = AtomicRenderer(protocol, root / 'output', notices=notices)
            request = {'id': 'validation', 'kind': 'training-validation', 'models': 'all', 'metrics': ['invalid_if_rate', 'syllable_accuracy']}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', MissingFigureInput)
                result = renderer.render(request, source, 'bilstm')
            self.assertEqual(len(result.paths), 2)
            self.assertEqual(result.skipped, 1)
            self.assertEqual(len(caught), 1)
            self.assertIn('syllable_accuracy', str(caught[0].message))
            self.assertEqual(len(notices.messages), 1)
            metadata = json.loads(result.paths[0].with_suffix('.metadata.json').read_text())
            width = metadata['resolved_data']['figure_inches'][0] * 25.4
            panel = metadata['resolved_data']['panel_bounds']
            self.assertAlmostEqual(width * panel[2], protocol.style['layout']['panel_width_mm'])
            self.assertGreater(width * panel[0], protocol.style['layout']['left_mm'])
            self.assertTrue(all(path.stat().st_size for path in result.paths))

    def test_fit_preserves_square_map_and_colorbar_size(self):
        with matplotlib.rc_context():
            protocol = load_protocol()
            apply_style(protocol)
            fig, ax, cax = atomic_layout(protocol, projection='map', colorbar=True)
            try:
                image = ax.imshow(np.arange(9).reshape(3, 3))
                fig.colorbar(image, cax=cax).set_label('Long colorbar description')
                ax.set_ylabel('A long axis description')
                fig.canvas.draw()
                before = [axis.get_window_extent().size.copy() for axis in (ax, cax)]
                fit_atomic_content(fig, protocol)
                fig.canvas.draw()
                for axis, size in zip((ax, cax), before):
                    np.testing.assert_allclose(axis.get_window_extent().size, size)
            finally:
                plt.close(fig)


if __name__ == '__main__':
    unittest.main()
