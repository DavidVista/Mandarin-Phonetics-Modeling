"""Small checks for pipeline publication and variable figure inventories."""
import json
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from phonetics.research.artifacts import research_run
from phonetics.visualization.atomic import RenderResult
from phonetics.visualization.pipeline import render_report_figures


class PipelineFigureTests(unittest.TestCase):
    def test_training_workflow_exports_atomic_pairs_and_links(self):
        from phonetics.workflows import run_workflow, validate_workflow_result
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            run = base / 'run'
            (run / 'seed-0').mkdir(parents=True)
            contents = {
                'seed-0/history.json': {'epochs': [{'epoch': 1, 'train': {'objective': .6}, 'validation': {'objective': .5}}]},
                'seed-0/summary.json': {'best_epoch': 1},
                'summary.json': {'status': 'complete', 'seed_results': [{'seed': 0, 'best_epoch': 1, 'test_metrics': {'objective': .4}}]},
            }
            hashes = {}
            for name, value in contents.items():
                path = run / name
                path.write_text(json.dumps(value))
                hashes[name] = sha256(path.read_bytes()).hexdigest()
            (run / 'manifest.json').write_text(json.dumps({
                'schema_version': 2, 'run_type': 'training_run', 'status': 'complete', 'model_id': 'components',
                'experiment_id': 'fixture', 'experiment_hashes': {'manifest.json': '0' * 64}, 'seeds': [0],
                'config': {'architecture': {'encoder': {'type': 'bilstm'}}}, 'artifacts': hashes,
            }))
            result = run_workflow({'id': 'training', 'workflow': 'training-report', 'parameters': {'training_runs': {'components': str(run)}}}, base / 'reports')
            validate_workflow_result(result)
            figures = result / 'figures/bilstm-training/objectives'
            page = (result / 'report.md').read_text()
            for split in ('train', 'validation'):
                for suffix in ('png', 'eps'):
                    path = figures / f'objectives-components-{split}.{suffix}'
                    self.assertTrue(path.is_file())
                    self.assertIn(path.relative_to(result).as_posix(), page)
            self.assertFalse((result / 'learning-curves.png').exists())

    def test_distribution_workflow_registers_atomic_outputs(self):
        from phonetics.research.dimsim_distribution import DimsimDistributionConfig, run_dimsim_distribution
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            evaluation = base / "evaluation"
            evaluation.mkdir()
            (evaluation / "manifest.json").write_text('{}')
            plot = {"distance": np.array([1.]), "overlap_mask": np.array(["000"]),
                    "initial_contribution": np.array([.2]), "final_contribution": np.array([.5]),
                    "tone_contribution": np.array([.3])}
            rows = [{"bin": "[0,10)", "initial_share": .2, "final_share": .5, "tone_share": .3}]

            def render(root, *args, **kwargs):
                figures = root / 'figures/dimsim-distribution/distributions'
                figures.mkdir(parents=True)
                for suffix in ('png', 'eps', 'metadata.json'):
                    (figures / f'example.{suffix}').write_text('fixture')
                return RenderResult(paths=[figures / 'example.png', figures / 'example.eps'])

            with (patch('phonetics.research.dimsim_distribution.compute_retained_population', return_value=({}, {"metric_provenance": {}})),
                  patch('phonetics.research.dimsim_distribution.retained_distribution_data', return_value=(plot, rows)),
                  patch('phonetics.research.dimsim_distribution.summarize_population', return_value={}),
                  patch('phonetics.research.dimsim_distribution.render_report_figures', side_effect=render)):
                root = run_dimsim_distribution(DimsimDistributionConfig(base, 'example', evaluation, '0' * 64))
            manifest = json.loads((root / 'manifest.json').read_text())
            self.assertEqual(manifest['status'], 'complete')
            self.assertEqual(len(manifest['generated_artifacts']), 3)
            self.assertTrue(all(name in manifest['required_artifacts'] for name in manifest['generated_artifacts']))

    def test_geometry_pipeline_uses_atomic_requests_without_residuals(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps({"models": ["future-model"], "seeds": [1]}))
            with patch("phonetics.visualization.pipeline.AtomicRenderer") as renderer:
                renderer.return_value.render.return_value = RenderResult()
                render_report_figures(root, "geometry", "future")
            requests = [call.args[0] for call in renderer.return_value.render.call_args_list]
            self.assertEqual({request["kind"] for request in requests},
                             {"distance-map", "neighborhood-map", "properties", "agreement-forest", "agreement-radar", "mask-coefficients"})
            self.assertEqual(len(requests), 7)
            self.assertEqual(sum(request["kind"] == "mask-coefficients" for request in requests), 2)
            self.assertTrue(renderer.return_value.render.call_args.args[1].publishing)

    def test_research_manifest_includes_only_generated_figure_files(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            input_root = base / "input"
            input_root.mkdir()
            (input_root / "manifest.json").write_text('{}')
            with research_run(base, "example", "run", [input_root], {}, [], {"config.json", "data/numbers.json"}) as (root, manifest):
                (root / "data/numbers.json").write_text('[1, 2]')
                figure_root = root / "figures/example-geometry/properties"
                figure_root.mkdir(parents=True)
                generated = []
                for suffix, payload in (("png", b"PNG"), ("eps", b"EPS"), ("metadata.json", b"{}")):
                    path = figure_root / f"score.{suffix}"
                    path.write_bytes(payload)
                    generated.append(path.relative_to(root).as_posix())
                manifest["generated_artifacts"] = generated
            result = json.loads((root / "manifest.json").read_text())
            self.assertEqual(result["status"], "complete")
            self.assertEqual(set(result["required_artifacts"]), {"config.json", "data/numbers.json", *generated})
            self.assertEqual({row["path"] for row in result["artifacts"]}, set(result["required_artifacts"]))


if __name__ == "__main__":
    unittest.main()
