"""Generated SDK snapshots and exact input pins without ML execution."""
import ast
import json
from pathlib import Path
import subprocess
import sys
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from phonetics.execution import create_job, validate_job
from phonetics.pipeline import load_config
import test_character_experiment as fixtures


class PipelineNotebookTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.CharacterExperimentTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        self.experiment = self.fixture.build()
        self.config = load_config(PROJECT / 'configs/notebook/experiment.bilstm.json')
        self.config['execution'].pop('additional_model_ids', None)
        self.config['experiment'] = self.fixture.config
        self.config['experiment_id'] = self.experiment.name
        self.config['paths']['generated'] = str(self.root / 'generated')

    def test_schema_pins_order_and_isolated_sdk_import(self):
        import nbformat
        job = create_job(self.config, 'training', self.experiment, model_id='syllable')
        self.assertLess(Path(job['notebook']).stat().st_size, 1_000_000)
        notebook = nbformat.read(job['notebook'], as_version=4)
        nbformat.validate(notebook)
        cells = {c.id: c.source for c in notebook.cells}
        self.assertLess(list(cells).index('dependencies'), list(cells).index('sdk'))
        for cell in notebook.cells:
            if cell.cell_type == 'code':
                ast.parse(cell.source)
                self.assertNotIn('%%writefile', cell.source)
                self.assertNotIn('RUN_TRAINING', cell.source)
        self.assertIn(validate_job(job['path'])['input_manifest_sha256'], cells['configuration'])
        self.assertIn('allow_execution=True', cells['run'])
        script = cells['sdk'] + '''
restored = {p.relative_to(SDK_ROOT / "phonetics").as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (SDK_ROOT / "phonetics").rglob("*") if p.is_file()}
assert restored == EXPECTED_SOURCE_SHA256
''' + cells['configuration'] + '\nfrom phonetics.cli import main\nmain(["--help"])\nassert "torch" not in sys.modules\n'
        # A script file avoids Windows command-line length limits.
        path = self.root / 'bootstrap.py'
        path.write_text(script, encoding='utf-8')
        result = subprocess.run([sys.executable, '-S', str(path)], cwd=self.root,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('generate-notebooks', result.stdout)

    def test_compressed_sdk_rejects_payload_with_changed_source(self):
        from phonetics.execution import sdk_hashes
        from phonetics.notebooks import _sdk_bootstrap

        hashes = sdk_hashes({'__init__.py': '# original\n'})
        script = self.root / 'mismatched-bootstrap.py'
        script.write_text(_sdk_bootstrap({'__init__.py': '# replaced\n'}, hashes), encoding='utf-8')
        result = subprocess.run([sys.executable, '-S', str(script)], cwd=self.root,
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('SDK checksum mismatch: __init__.py', result.stderr)

    def test_tampering_and_deterministic_regeneration(self):
        job = create_job(self.config, 'training', self.experiment, model_id='syllable')
        before = Path(job['notebook']).read_bytes()
        self.assertEqual(job, create_job(self.config, 'training', self.experiment, model_id='syllable'))
        self.assertEqual(before, Path(job['notebook']).read_bytes())
        (Path(job['path']) / 'job.json').write_text('{}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            validate_job(job['path'])

    def test_generation_preserves_input(self):
        before = {p: p.read_bytes() for p in self.experiment.rglob('*') if p.is_file()}
        create_job(self.config, 'training', self.experiment, model_id='components')
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.assertNotIn('torch', sys.modules)

    def test_all_objectives_validate_once_without_copying_data(self):
        from unittest.mock import patch
        from phonetics.notebooks import generate_notebooks
        from phonetics.experiment import validate_experiment
        self.config['paths']['experiments'] = str(self.experiment.parent)
        with patch('phonetics.experiment.validate_experiment', wraps=validate_experiment) as check, patch('phonetics.execution.shutil.copytree', side_effect=AssertionError('must not copy experiment')):
            jobs = generate_notebooks(self.config, stage='training')
        self.assertEqual(check.call_count, 1)
        self.assertEqual(len(jobs), len(self.config['experiment']['model_ids']))
        for job in jobs:
            self.assertFalse((Path(job['path']) / 'input').exists())
            self.assertFalse((Path(job['path']) / 'sdk').exists())

    def test_selected_training_models_generate_only_requested_jobs(self):
        from phonetics.notebooks import generate_notebooks

        self.config['paths']['experiments'] = str(self.experiment.parent)
        self.config['execution']['additional_model_ids'] = [
            'components-acoustic-lambda-3', 'syllable-acoustic-lambda-10']
        selected = ['syllable-acoustic-lambda-10', 'components-acoustic-lambda-3']
        jobs = generate_notebooks(self.config, stage='training', model_ids=selected)
        self.assertEqual([job['model_id'] for job in jobs], selected)

        with self.assertRaisesRegex(ValueError, '--models'):
            generate_notebooks(self.config, stage='training', model_ids=['pretrained-bert'])
        with self.assertRaisesRegex(ValueError, '--models'):
            generate_notebooks(self.config, stage='ready', model_ids=selected)

    def test_register_generated_training_job_for_result_import(self):
        from phonetics.execution import register_pending_job

        self.config['paths']['experiments'] = str(self.experiment.parent)
        self.config['paths']['state'] = str(self.root / 'state.json')
        job = create_job(self.config, 'training', self.experiment, model_id='syllable')
        pending = register_pending_job(self.config, job['path'])
        self.assertEqual(pending['job_id'], job['job_id'])
        self.assertEqual(pending['model_id'], 'syllable')
        state = json.loads(Path(self.config['paths']['state']).read_text(encoding='utf-8'))
        self.assertEqual(state['waiting']['job_id'], job['job_id'])
        with self.assertRaisesRegex(ValueError, 'already has a pending'):
            register_pending_job(self.config, job['path'])

    def test_notebook_content_tampering_is_rejected(self):
        from phonetics.notebooks import training_notebook_matches

        job = create_job(self.config, 'training', self.experiment, model_id='syllable')
        notebook = json.loads(Path(job['notebook']).read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['id'] == 'run':
                cell['source'] = ['pass\n']
        tampered = self.root / 'tampered.ipynb'
        tampered.write_text(json.dumps(notebook), encoding='utf-8')
        self.assertFalse(training_notebook_matches(tampered, job, self.config['notebooks']['install_dependencies']))

        notebook = json.loads(Path(job['notebook']).read_text(encoding='utf-8'))
        cells = {cell['id']: cell for cell in notebook['cells']}
        cells['sdk']['source'] = [line for line in cells['sdk']['source']
                                  if 'sys.path.insert' not in line]
        cells['run']['source'] = ['if False:\n'] + ['    ' + line for line in cells['run']['source']]
        tampered.write_text(json.dumps(notebook), encoding='utf-8')
        self.assertFalse(training_notebook_matches(tampered, job, self.config['notebooks']['install_dependencies']))

    def test_corrupt_notebook_sdk_payload_is_rejected(self):
        import base64, gzip
        from phonetics.notebooks import training_notebook_matches

        job = create_job(self.config, 'training', self.experiment, model_id='syllable')
        notebook = json.loads(Path(job['notebook']).read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['id'] == 'sdk':
                cell['source'] = ["SDK_PAYLOAD = ''\n" if line.startswith('SDK_PAYLOAD = ') else line
                                  for line in cell['source']]
        tampered = self.root / 'corrupt-sdk.ipynb'
        tampered.write_text(json.dumps(notebook), encoding='utf-8')
        self.assertFalse(training_notebook_matches(tampered, job, self.config['notebooks']['install_dependencies']))

        notebook = json.loads(Path(job['notebook']).read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['id'] == 'sdk':
                encoded = next(line.split('=', 1)[1].strip().strip("'\"\n")
                               for line in cell['source'] if line.startswith('SDK_PAYLOAD = '))
                sources = json.loads(gzip.decompress(base64.b64decode(encoded)))
                sources[next(iter(sources))] = None
                replacement = base64.b64encode(gzip.compress(json.dumps(sources).encode(), mtime=0)).decode()
                cell['source'] = [f"SDK_PAYLOAD = {replacement!r}\n" if line.startswith('SDK_PAYLOAD = ') else line
                                  for line in cell['source']]
        tampered.write_text(json.dumps(notebook), encoding='utf-8')
        self.assertFalse(training_notebook_matches(tampered, job, self.config['notebooks']['install_dependencies']))

    def test_notebook_critical_variable_overrides_are_rejected(self):
        from phonetics.notebooks import training_notebook_matches

        job = create_job(self.config, 'training', self.experiment, model_id='syllable')
        notebook = json.loads(Path(job['notebook']).read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['id'] == 'sdk':
                cell['source'].append('SDK_ROOT = Path("wrong")\n')
            elif cell['id'] == 'configuration':
                cell['source'].append('OUTPUT_PATH = Path("wrong")\n')
            elif cell['id'] == 'run':
                cell['source'].append('JOB_PATH = Path("wrong")\n')
        tampered = self.root / 'overridden.ipynb'
        tampered.write_text(json.dumps(notebook), encoding='utf-8')
        self.assertFalse(training_notebook_matches(tampered, validate_job(job['path']), self.config['notebooks']['install_dependencies']))

    def test_register_job_allows_idle_state_from_previous_sdk(self):
        from phonetics.execution import _write_state, load_state, register_pending_job

        self.config['paths']['experiments'] = str(self.experiment.parent)
        self.config['paths']['state'] = str(self.root / 'state.json')
        job = create_job(self.config, 'training', self.experiment, model_id='syllable')
        state = load_state(self.config)
        state['identity']['sdk_sha256'] = '0' * 64
        _write_state(self.config['paths']['state'], state)
        pending = register_pending_job(self.config, job['path'])
        self.assertEqual(pending['job_id'], job['job_id'])

    def test_relocated_experiment_uses_current_path_and_preserves_old_job(self):
        import json, shutil
        first = create_job(self.config,'training',self.experiment,model_id='syllable')
        old_files = {p:p.read_bytes() for p in Path(first['path']).rglob('*') if p.is_file()}
        moved = self.root/'relocated'/self.experiment.name
        shutil.copytree(self.experiment,moved)
        shutil.rmtree(self.experiment)
        second = create_job(self.config,'training',moved,model_id='syllable')
        self.assertNotEqual(first['job_id'],second['job_id'])
        self.assertEqual(old_files,{p:p.read_bytes() for p in old_files})
        notebook = json.loads(Path(second['notebook']).read_text(encoding='utf-8'))
        cells = {c['id']:''.join(c['source']) for c in notebook['cells']}
        script = cells['sdk']+'\n'+cells['configuration']+f'\nassert INPUT_PATH == Path({str(moved.resolve())!r})\nassert "torch" not in sys.modules\n'
        path = self.root/'relocation.py';path.write_text(script,encoding='utf-8')
        result = subprocess.run([sys.executable,'-S',str(path)],cwd=self.root,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        attached = self.root/'attached'/'experiment'
        shutil.copytree(moved,attached)
        (moved/'manifest.json').write_text('{}',encoding='utf-8')
        mapping = f'\nREAL_PATH = Path\ndef mapped_path(value):\n    return REAL_PATH({str(attached.parent)!r}) if str(value) == "/kaggle/input" else REAL_PATH(value)\nmapped_path.cwd = REAL_PATH.cwd\nPath = mapped_path\n'
        script = cells['sdk']+mapping+cells['configuration']+f'\nassert INPUT_PATH == REAL_PATH({str(attached.resolve())!r})\nassert "torch" not in sys.modules\n'
        path.write_text(script,encoding='utf-8')
        result = subprocess.run([sys.executable,'-S',str(path)],cwd=self.root,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_changed_config_and_nested_output_are_rejected(self):
        self.config['experiment']['training']['epochs'] += 1
        with self.assertRaisesRegex(ValueError, 'differs from the configured experiment'):
            create_job(self.config, 'training', self.experiment, model_id='syllable')
        self.config['experiment']['training']['epochs'] -= 1
        self.config['paths']['generated'] = str(self.experiment/'generated')
        with self.assertRaisesRegex(ValueError, 'outside its input tree'):
            create_job(self.config, 'training', self.experiment, model_id='syllable')
