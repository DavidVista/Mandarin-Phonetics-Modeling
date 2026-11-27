"""Local workflow adapters validate inputs before optional analysis dependencies."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT/'src'), str(PROJECT/'tests')]
from phonetics.workflows import resolve_parameters, workflow_pins, run_workflow, validate_workflow_result
from phonetics.workflows import package_workflow, workflow_contract
from phonetics import workflows
from phonetics.artifacts import sha256_file, write_json
from training_fixtures import make_training_fixture


class WorkflowTests(unittest.TestCase):
    def test_training_report_rejects_replacement_after_pinning(self):
        with tempfile.TemporaryDirectory(dir=PROJECT / 'tests') as directory:
            root = Path(directory)
            run = root / 'components'
            (run / 'seed-0').mkdir(parents=True)
            workflow = {'id': 'report', 'workflow': 'training-report',
                        'parameters': {'training_runs': {'components': str(run)}}}
            manifest_path = run / 'manifest.json'
            summary_path = run / 'summary.json'
            history_path = run / 'seed-0/history.json'
            summary = {'status': 'complete', 'seed_results': [{'seed': 0, 'test_metrics': {'objective': 1}}]}
            history = {'epochs': [{'epoch': 1, 'train': {'objective': 1}, 'validation': {'objective': 1}}]}

            for filename in ('manifest.json', 'summary.json', 'seed-0/history.json'):
                with self.subTest(filename=filename):
                    write_json(summary_path, summary)
                    write_json(history_path, history)
                    manifest = {'run_type': 'training_run', 'status': 'complete', 'model_id': 'components',
                                'experiment_id': 'mock', 'experiment_hashes': {'manifest.json': 'a' * 64}, 'seeds': [0],
                                'artifacts': {file.relative_to(run).as_posix(): sha256_file(file)
                                              for file in (summary_path, history_path)}}
                    write_json(manifest_path, manifest)
                    pins = workflow_pins(workflow)
                    dispatch = workflows._dispatch

                    def replace_then_dispatch(*args):
                        if filename == 'seed-0/history.json':
                            write_json(history_path, {'epochs': []})
                        else:
                            write_json(summary_path, {'status': 'complete', 'seed_results': [
                                {'seed': 0, 'test_metrics': {'objective': 9}},
                            ]})
                            if filename == 'manifest.json':
                                manifest['artifacts']['summary.json'] = sha256_file(summary_path)
                                write_json(manifest_path, manifest)
                        return dispatch(*args)

                    with patch.object(workflows, '_dispatch', side_effect=replace_then_dispatch):
                        with self.assertRaisesRegex(ValueError, 'checksum mismatch: ' + filename):
                            run_workflow(workflow, root / 'reports', expected_input_pins=pins)
                    self.assertFalse((root / 'reports' / 'report').exists())

    def test_training_report_relocates_inputs_and_requires_matching_runs(self):
        with tempfile.TemporaryDirectory(dir=PROJECT / 'tests') as directory:
            root = Path(directory)
            runs = {model: str(root / model) for model in ('components', 'acoustic')}
            workflow = {'id': 'report', 'workflow': 'training-report',
                        'parameters': {'training_runs': runs}}
            for model, directory in runs.items():
                run = Path(directory)
                run.mkdir()
                summary = run / 'summary.json'
                write_json(summary, {'status': 'complete', 'seed_results': [{'seed': 0, 'test_metrics': {'objective': 1}}]})
                write_json(run / 'manifest.json', {
                    'run_type': 'training_run', 'status': 'complete', 'model_id': model,
                    'experiment_id': 'mock', 'experiment_hashes': {'manifest.json': 'a' * 64}, 'seeds': [0],
                    'artifacts': {'summary.json': sha256_file(summary)},
                })
            package_workflow(workflow, root / 'job')
            relocated = json.loads((root / 'job' / 'workflow.json').read_text(encoding='utf-8'))
            self.assertEqual(workflow_contract(workflow), workflow_contract(relocated))
            result = run_workflow(workflow, root / 'reports')
            self.assertEqual((result / 'report.md').read_text(encoding='utf-8').count('| 0 | objective | 1 |'), 2)

            path = Path(runs['acoustic']) / 'manifest.json'
            manifest = json.loads(path.read_text(encoding='utf-8'))
            for difference in ({'experiment_hashes': {'manifest.json': 'b' * 64}}, {'seeds': [1]}):
                with self.subTest(difference=difference):
                    write_json(path, {**manifest, **difference})
                    with self.assertRaisesRegex(ValueError, 'same experiment and seed set'):
                        run_workflow({**workflow, 'id': 'mismatch'}, root / 'reports')
                    self.assertFalse((root / 'reports' / 'mismatch').exists())


    def test_config_rejects_unknown_parameters_and_unsupported_character_inputs(self):
        with self.assertRaisesRegex(ValueError,'invalid'):
            resolve_parameters('dimsim-distribution',{'evaluation_root':'x','typo':True},str)
        with tempfile.TemporaryDirectory(dir=PROJECT/'tests') as directory:
            root=Path(directory);(root/'data').write_text('x')
            from phonetics.bundles import seal_bundle
            seal_bundle(root,'character_experiment',{})
            workflow={'id':'report','workflow':'dimsim-distribution','parameters':{'evaluation_root':str(root)}}
            with self.assertRaisesRegex(ValueError,'character evaluation is separate'):
                workflow_pins(workflow)

    def test_reference_geometry_checks_base_before_calculation(self):
        with tempfile.TemporaryDirectory(dir=PROJECT/'tests') as directory:
            root = Path(directory)
            params = {'base_root':str(root/'base'), 'zh_cn_root':str(root/'zh'), 'evaluation_root':str(root/'eval')}
            workflow = {'id':'report','workflow':'reference-geometry','parameters':params}
            with self.assertRaisesRegex(ValueError, 'Base embedding bundle is missing'):
                workflow_pins(workflow)
            base = root/'base'; base.mkdir()
            (base/'manifest.json').write_text(json.dumps({'model':{'padding':'legacy_one_second'}}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'requires padding=none'):
                workflow_pins(workflow)
            params['base_manifest_sha256'] = '0'*64
            with self.assertRaisesRegex(ValueError, 'Base embedding manifest SHA256 mismatch'):
                workflow_pins(workflow)
