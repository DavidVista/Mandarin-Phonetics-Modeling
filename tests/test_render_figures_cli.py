"""Small CLI and preflight checks; no training or archived inputs."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from phonetics.cli import main
from phonetics.visualization.config import load_render_config, render_from_config


class RenderFiguresCliTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        source = self.root / 'inputs/distribution'
        (source / 'data').mkdir(parents=True)
        (source / 'manifest.json').write_text('{"schema_version":1}')
        (source / 'config.json').write_text('{}')
        np.savez(source / 'data/distribution_plot_data.npz', distance=[1., 2.], overlap_mask=['000', '001'],
                 full_histogram_edges=[0., 1., 3.], detail_values=[1., 2.])
        self.path = self.root / 'figures.toml'
        self.header = '''schema_version = 1
input_root = "inputs"
output_root = "output"
'''
        self.path.write_text(self.header + '''
[[sources]]
id = "distribution"
kind = "distribution"
mode = "dimsim"
path = "distribution"
[[sources]]
id = "absent"
kind = "distribution"
mode = "dimsim"
path = "absent"
[[figures]]
id = "ecdf"
kind = "distribution"
source = "distribution"
metrics = ["ecdf"]
[[figures]]
id = "missing"
kind = "distribution"
source = "absent"
metrics = ["ecdf"]
''')

    def test_cli_selection_paths_and_style_overrides(self):
        output = self.root / 'custom'
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(main(['render-figures', '--config', str(self.path), '--output-root', str(output),
                                   '--only', 'ecdf', '--font-scale', '1.1', '--set-style', 'font.tick_pt=10']), 0)
        summary = json.loads(stdout.getvalue())
        self.assertEqual(summary['created_pairs'], 1)
        self.assertEqual(summary['warnings'], 0)
        figure = output / 'figures/dimsim-distribution/distributions/ecdf-ecdf'
        self.assertTrue(figure.with_suffix('.png').is_file())
        self.assertTrue(figure.with_suffix('.eps').is_file())
        metadata = json.loads(figure.with_suffix('.metadata.json').read_text())
        self.assertEqual(metadata['resolved_style']['font']['tick_pt'], 11.)
        with self.assertRaises(FileExistsError):
            render_from_config(self.path, output_root=output, only=['ecdf'])

    def test_missing_source_warns_and_unknown_request_fails(self):
        with self.assertWarns(UserWarning):
            result = render_from_config(self.path, only=['missing'])
        self.assertEqual(result['created_pairs'], 0)
        self.assertEqual(result['skipped'], 1)
        self.assertGreater(result['warnings'], 0)
        with self.assertRaisesRegex(ValueError, '--only'):
            render_from_config(self.path, only=['unknown'])
        self.path.write_text(self.path.read_text() + '\nunsupported = true\n')
        with self.assertRaisesRegex(ValueError, 'invalid keys'):
            load_render_config(self.path)

    def test_output_collision_fails_before_rendering(self):
        root = self.root / 'inputs/geometry'
        root.mkdir()
        identity = {'models': ['c', 'b-c'], 'seeds': [0]}
        (root / 'config.json').write_text(json.dumps(identity))
        (root / 'manifest.json').write_text(json.dumps({'schema_version': 1, 'identity': identity}))
        self.path.write_text(self.header + '''
[[sources]]
id = "geometry"
kind = "geometry"
mode = "model"
path = "geometry"
[[figures]]
id = "a-b"
source = "geometry"
kind = "distance-map"
models = ["c"]
[[figures]]
id = "a"
source = "geometry"
kind = "distance-map"
models = ["b-c"]
''')
        with patch('phonetics.visualization.config.AtomicRenderer.render') as render:
            with self.assertRaisesRegex(ValueError, 'Duplicate output'):
                render_from_config(self.path)
            render.assert_not_called()


if __name__ == '__main__':
    unittest.main()
