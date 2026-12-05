"""Generate optional notebook clients from configured jobs and current SDK files."""
from __future__ import annotations

import ast
import base64
import binascii
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zlib

from .artifacts import write_json
from .architecture import BERT_REQUIREMENTS
from .bert import is_bert
from .execution import sdk_files, validate_job


def _cell(kind, source, identifier):
    value = {'cell_type': kind, 'id': identifier, 'metadata': {}, 'source': source.splitlines(keepends=True)}
    if kind == 'code':
        value.update(execution_count=None, outputs=[])
    return value


def _write_notebook(target, document):
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".notebook-", suffix=".tmp", dir=target.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        write_json(temporary, document)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def training_notebook_matches(path, job, install_dependencies):
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        metadata = document["metadata"]
        if (document["nbformat"] != 4 or metadata["job_id"] != job["job_id"]
                or metadata["source_sha256"] != job["sources"]):
            return False
        code_cells = [cell for cell in document["cells"] if cell["cell_type"] == "code"]
        if [cell.get("id") for cell in code_cells] != ["dependencies", "sdk", "configuration", "run"]:
            return False
        code = {cell["id"]: "".join(cell["source"]) for cell in code_cells}
        if not all(code.get(name, "").strip() for name in ("dependencies", "sdk", "configuration", "run")):
            return False
        # Read the dependency cell so notebooks generated before cache reuse still match.
        marker = ("subprocess.check_call(" if install_dependencies
                  else 'print("Install these dependencies before running:"')
        if marker not in code["dependencies"]:
            return False
        sdk_tree = ast.parse(code["sdk"])
        literals = {}
        for node in sdk_tree.body:
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in {"SDK_PAYLOAD", "EXPECTED_SOURCE_SHA256"}:
                literals[target.id] = ast.literal_eval(node.value)
        if set(literals) != {"SDK_PAYLOAD", "EXPECTED_SOURCE_SHA256"}:
            return False
        if literals["EXPECTED_SOURCE_SHA256"] != job["sources"]:
            return False
        sources = json.loads(gzip.decompress(base64.b64decode(literals["SDK_PAYLOAD"])))
        if (not isinstance(sources, dict)
                or not all(isinstance(name, str) and isinstance(body, str)
                           for name, body in sources.items())):
            return False
        if set(sources) != set(job["sources"]):
            return False
        if {name: hashlib.sha256(body.encode("utf-8")).hexdigest()
                for name, body in sources.items()} != job["sources"]:
            return False
        def top_level_values(tree):
            for node in tree.body:
                yield node
                if isinstance(node, ast.Assign):
                    yield node.value
                elif isinstance(node, ast.Expr):
                    yield node.value

        def has_top_level_assignment(tree, name):
            return any(isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
                       for node in tree.body)

        def target_names(target):
            if isinstance(target, ast.Name):
                yield target.id
            elif isinstance(target, (ast.Tuple, ast.List)):
                for element in target.elts:
                    yield from target_names(element)
            elif isinstance(target, ast.Starred):
                yield from target_names(target.value)

        def assignment_count(tree, name):
            count = 0
            for node in ast.walk(tree):
                targets = []
                if isinstance(node, ast.Assign):
                    targets = node.targets
                elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr, ast.For)):
                    targets = [node.target]
                if any(name in set(target_names(target)) for target in targets):
                    count += 1
            return count

        def has_top_level_call(tree, name, *, keyword=None):
            for node in top_level_values(tree):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != name:
                    continue
                if keyword is None or any(arg.arg == keyword and isinstance(arg.value, ast.Constant)
                                          and arg.value.value is True for arg in node.keywords):
                    return True
            return False

        def has_top_level_attribute_call(tree, base, attribute):
            for node in top_level_values(tree):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == attribute):
                    continue
                value = node.func.value
                if isinstance(value, ast.Name) and value.id == base:
                    return True
                if (isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name)
                        and value.value.id == base):
                    return True
            return False

        def has_top_level_import(tree, module, name):
            return any(isinstance(node, ast.ImportFrom) and node.module == module
                       and any(alias.name == name for alias in node.names) for node in tree.body)

        def is_name(node, name):
            return isinstance(node, ast.Name) and node.id == name

        def is_call(node, name, args=()):
            return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == name and len(node.args) == len(args)
                    and not node.keywords
                    and all(is_name(actual, expected) for actual, expected in zip(node.args, args)))

        sdk_tree = ast.parse(code["sdk"])
        sdk_root_assignments = [node for node in sdk_tree.body
                                if isinstance(node, ast.Assign)
                                and any(isinstance(target, ast.Name) and target.id == "SDK_ROOT"
                                        for target in node.targets)]
        sdk_root_value = sdk_root_assignments[0].value if len(sdk_root_assignments) == 1 else None
        if (assignment_count(sdk_tree, "SDK_PAYLOAD") != 1
                or assignment_count(sdk_tree, "EXPECTED_SOURCE_SHA256") != 1
                or assignment_count(sdk_tree, "SDK_TEMP") != 1
                or assignment_count(sdk_tree, "SDK_ROOT") != 1
                or not (isinstance(sdk_root_value, ast.Call) and is_name(sdk_root_value.func, "Path")
                        and len(sdk_root_value.args) == 1 and not sdk_root_value.keywords
                        and isinstance(sdk_root_value.args[0], ast.Attribute)
                        and is_name(sdk_root_value.args[0].value, "SDK_TEMP")
                        and sdk_root_value.args[0].attr == "name")):
            return False
        sdk_path_calls = [node for node in top_level_values(sdk_tree)
                          if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                              and node.func.attr == "insert" and isinstance(node.func.value, ast.Attribute)
                              and node.func.value.attr == "path" and isinstance(node.func.value.value, ast.Name)
                              and node.func.value.value.id == "sys")]
        if (len(sdk_path_calls) != 1 or len(sdk_path_calls[0].args) != 2
                or sdk_path_calls[0].keywords
                or not (isinstance(sdk_path_calls[0].args[0], ast.Constant)
                        and sdk_path_calls[0].args[0].value == 0)
                or not is_call(sdk_path_calls[0].args[1], "str", ("SDK_ROOT",))):
            return False
        required_configuration = (
            f"JOB_ID = {job['job_id']!r}",
            f"EXPECTED_INPUT_MANIFEST_SHA256 = {job['input_manifest_sha256']!r}",
        )
        if any(token not in code["configuration"] for token in required_configuration):
            return False
        configuration_tree = ast.parse(code["configuration"])
        run_tree = ast.parse(code["run"])
        validate_calls = [node for node in top_level_values(configuration_tree)
                          if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                          and node.func.id == "validate_job"]
        if (assignment_count(configuration_tree, "JOB_ID") != 1
                or assignment_count(configuration_tree, "EXPECTED_INPUT_MANIFEST_SHA256") != 1
                or assignment_count(sdk_tree, "SDK_ROOT") != 1
                or assignment_count(configuration_tree, "SDK_ROOT") != 0
                or assignment_count(run_tree, "SDK_ROOT") != 0
                or assignment_count(configuration_tree, "JOB_PATH") != 1
                or assignment_count(configuration_tree, "OUTPUT_PATH") != 1
                or not has_top_level_import(configuration_tree, "phonetics.execution", "validate_job")
                or len(validate_calls) != 1 or len(validate_calls[0].args) != 1
                or not is_name(validate_calls[0].args[0], "JOB_PATH")):
            return False
        if job.get("external_input"):
            if (not has_top_level_assignment(configuration_tree, "JOB_FILES")
                    or assignment_count(configuration_tree, "JOB_FILES") != 1
                    or assignment_count(configuration_tree, "INPUT_PATH") != 1):
                return False
        elif assignment_count(configuration_tree, "INPUT_PATH") != 0:
            return False
        if any(assignment_count(run_tree, name) for name in ("JOB_PATH", "OUTPUT_PATH", "INPUT_PATH")):
            return False
        execute_calls = [node for node in top_level_values(run_tree)
                         if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                         and node.func.id == "execute_job"]
        exact_execute = False
        if len(execute_calls) == 1:
            call = execute_calls[0]
            keyword_names = [keyword.arg for keyword in call.keywords]
            keywords = {keyword.arg: keyword.value for keyword in call.keywords if keyword.arg is not None}
            exact_execute = (len(call.args) == 2 and len(call.keywords) == 2
                             and keyword_names == ["allow_execution", "input_path"]
                             and is_name(call.args[0], "JOB_PATH")
                             and is_name(call.args[1], "OUTPUT_PATH")
                             and set(keywords) == {"allow_execution", "input_path"}
                             and isinstance(keywords["allow_execution"], ast.Constant)
                             and keywords["allow_execution"].value is True
                             and isinstance(keywords["input_path"], ast.Call)
                             and isinstance(keywords["input_path"].func, ast.Attribute)
                             and isinstance(keywords["input_path"].func.value, ast.Call)
                             and is_name(keywords["input_path"].func.value.func, "globals")
                             and not keywords["input_path"].func.value.args
                             and not keywords["input_path"].func.value.keywords
                             and keywords["input_path"].func.attr == "get"
                             and len(keywords["input_path"].args) == 1
                             and not keywords["input_path"].keywords
                             and isinstance(keywords["input_path"].args[0], ast.Constant)
                             and keywords["input_path"].args[0].value == "INPUT_PATH")
        required_run = (
            has_top_level_import(run_tree, "phonetics.execution", "execute_job"),
            exact_execute,
            has_top_level_attribute_call(run_tree, "shutil", "make_archive"),
            any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print"
                and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "Result:"
                for node in top_level_values(run_tree)),
        )
        return all(required_run)
    except (OSError, EOFError, SyntaxError, ValueError, KeyError, TypeError, AttributeError,
            binascii.Error, zlib.error):
        return False


def _sdk_bootstrap(sources, hashes):
    payload = json.dumps(sources, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    encoded = base64.b64encode(gzip.compress(payload, mtime=0)).decode("ascii")
    return f'''import base64, gzip, hashlib, json, shutil, sys, tempfile
from pathlib import Path
if "numpy" in sys.modules and sys.modules["numpy"].__version__ != "2.1.3":
    raise RuntimeError("Restart the kernel after installing NumPy 2.1.3")
if any(name == "phonetics" or name.startswith("phonetics.") for name in sys.modules):
    raise RuntimeError("Restart the kernel before loading the generated SDK")
SDK_PAYLOAD = {encoded!r}
EXPECTED_SOURCE_SHA256 = {hashes!r}
sources = json.loads(gzip.decompress(base64.b64decode(SDK_PAYLOAD)))
if sources.keys() != EXPECTED_SOURCE_SHA256.keys():
    raise RuntimeError("SDK file inventory mismatch")
SDK_TEMP = tempfile.TemporaryDirectory(prefix="phonetics-sdk-", dir=Path.cwd())
SDK_ROOT = Path(SDK_TEMP.name)
for name, body in sources.items():
    data = body.encode("utf-8")
    if hashlib.sha256(data).hexdigest() != EXPECTED_SOURCE_SHA256[name]:
        raise RuntimeError(f"SDK checksum mismatch: {{name}}")
    path = SDK_ROOT / "phonetics" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
sys.path.insert(0, str(SDK_ROOT))
'''


def render_job_notebook(job_path, *, install_dependencies=True, _sources=None):
    job_path = Path(job_path)
    from .execution import sdk_hashes
    sources = sdk_files() if _sources is None else _sources
    job = validate_job(job_path, expected_sources=sdk_hashes(sources))
    job_id = job['job_id']
    stage = job['stage']
    bert = stage == 'training' and is_bert(job.get('input_config') or {'architecture': {}})
    requirements = ['numpy==2.1.3', 'pypinyin==0.55.0']
    if stage == 'acoustic':
        requirements += ['soundfile==0.14.0', 'transformers==4.57.6', 'librosa==0.11.0']
    elif stage == 'visualization':
        requirements += ['dimsim==0.2.2', 'matplotlib==3.10.8', 'pandas==3.1.1', 'scipy==1.18.1']
    if bert:
        requirements += BERT_REQUIREMENTS
    install = ('import subprocess, sys\n'
               f'REQUIREMENTS = {requirements!r}\n'
               'subprocess.check_call([sys.executable, "-m", "pip", "install", *REQUIREMENTS])\n')
    if not install_dependencies:
        install = f'REQUIREMENTS = {requirements!r}\nprint("Install these dependencies before running:", REQUIREMENTS)\n'
    install += '''from importlib.metadata import version
for requirement in REQUIREMENTS:
    name, expected = requirement.split("==")
    if version(name) != expected:
        raise RuntimeError(f"Required {requirement}")
'''
    bootstrap = _sdk_bootstrap(sources, job["sources"])
    select = f'''JOB_ID = {job_id!r}
EXPECTED_INPUT_MANIFEST_SHA256 = {job['input_manifest_sha256']!r}
LOCAL_JOB = Path({str(job_path)!r})
candidates = [LOCAL_JOB] if LOCAL_JOB.is_dir() else []
if Path("/kaggle/input").is_dir():
    for candidate in Path("/kaggle/input").rglob("job.json"):
        try:
            if json.loads(candidate.read_text(encoding="utf-8")).get("job_id") == JOB_ID:
                candidates.append(candidate.parent)
        except (OSError, ValueError):
            continue
candidates = sorted(set(p.resolve() for p in candidates))
if len(candidates) != 1:
    raise RuntimeError(f"Attach exactly one input package for job {{JOB_ID}}; found {{len(candidates)}}")
JOB_PATH = candidates[0]
OUTPUT_PATH = Path.cwd() / "results" / JOB_ID
from phonetics.execution import validate_job
job = validate_job(JOB_PATH)
if job["input_manifest_sha256"] != EXPECTED_INPUT_MANIFEST_SHA256:
    raise RuntimeError("Input manifest pin mismatch")
print("Job:", JOB_ID, "Input SHA256:", EXPECTED_INPUT_MANIFEST_SHA256)
'''
    execute = ''
    if stage == 'training' and job.get('external_input'):
        files = {p.name: p.read_bytes().hex() for p in job_path.iterdir() if p.is_file()}
        reference = job['input_reference']
        select = f'''JOB_ID = {job_id!r}
EXPECTED_INPUT_MANIFEST_SHA256 = {job['input_manifest_sha256']!r}
JOB_PATH = SDK_ROOT / "job"
JOB_PATH.mkdir()
JOB_FILES = {files!r}
for name, body in JOB_FILES.items():
    (JOB_PATH / name).write_bytes(bytes.fromhex(body))
from phonetics.execution import validate_job
job = validate_job(JOB_PATH)
LOCAL_INPUT = Path({reference!r})
candidates = []
if (LOCAL_INPUT / "manifest.json").is_file() and hashlib.sha256((LOCAL_INPUT / "manifest.json").read_bytes()).hexdigest() == EXPECTED_INPUT_MANIFEST_SHA256:
    candidates.append(LOCAL_INPUT.resolve())
if Path("/kaggle/input").is_dir():
    for manifest in Path("/kaggle/input").rglob("manifest.json"):
        if hashlib.sha256(manifest.read_bytes()).hexdigest() == EXPECTED_INPUT_MANIFEST_SHA256:
            candidates.append(manifest.parent.resolve())
candidates = sorted(set(candidates))
if len(candidates) != 1:
    raise RuntimeError(f"Attach exactly one experiment bundle with SHA256 {{EXPECTED_INPUT_MANIFEST_SHA256}}; found {{len(candidates)}}")
INPUT_PATH = candidates[0]
if hashlib.sha256((INPUT_PATH / "manifest.json").read_bytes()).hexdigest() != EXPECTED_INPUT_MANIFEST_SHA256:
    raise RuntimeError("Experiment manifest mismatch")
OUTPUT_PATH = Path.cwd() / "results" / JOB_ID
print("Experiment:", INPUT_PATH, "SHA256:", EXPECTED_INPUT_MANIFEST_SHA256)
'''
    if bert:
        select += '\nimport os\nBERT_SNAPSHOT = ""  # Optional path to a pinned snapshot for offline use.\n'
        execute += 'if BERT_SNAPSHOT:\n    os.environ["PHONETICS_BERT_SNAPSHOT"] = BERT_SNAPSHOT\n'
    if stage in ('acoustic', 'training'):
        execute += '''from importlib.metadata import version
if version("torch").split("+", 1)[0] != "2.11.0":
    raise RuntimeError("Use Torch 2.11.0; install the CPU/CUDA build appropriate to this environment")
'''
    execute += '''from phonetics.execution import execute_job
result = execute_job(JOB_PATH, OUTPUT_PATH, allow_execution=True, input_path=globals().get("INPUT_PATH"))
import shutil
archive = shutil.make_archive(str(OUTPUT_PATH), "zip", root_dir=result)
print("Result:", result, "Download:", archive)
if job["stage"] == "training":
    print("Run tree:", Path("runs") / job["experiment_id"] / job["parameters"]["model_id"] / job["parameters"]["run_id"])
'''
    title = f'{stage.capitalize()} — {job["parameters"].get("model_id", job_id[:12])}'
    if 'reference_id' in job:
        title = f'Acoustic reference — {job["parameters"]["model"]["id"]}'
    document = {'nbformat': 4, 'nbformat_minor': 5,
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                             'language_info': {'name': 'python'}, 'job_id': job_id,
                             'source_sha256': job['sources']},
                'cells': [_cell('markdown', f'# {title}\n\n' + ('Attach the original experiment bundle as an input dataset. The job manifest is embedded; no copied input package is needed. ' if job.get('external_input') else 'Attach the accompanying job directory as an input dataset. ')
                               + 'Run cells in order. The final cell executes the configured stage. '
                               'ML stages require Torch 2.11.0.\n', 'overview'),
                          _cell('code', install, 'dependencies'), _cell('code', bootstrap, 'sdk'),
                          _cell('code', select, 'configuration'), _cell('code', execute, 'run')]}
    target = job_path.parent.parent / 'notebooks' / f'{stage}-{job_id[:16]}.ipynb'
    _write_notebook(target, document)
    return target


def generate_notebooks(config, *, stage='ready', refresh_sdk=False, model_ids=None):
    from .execution import create_job, load_state, refresh_training_sdk, training_model_ids
    if config['schema_version'] != 2:
        raise ValueError('notebook generation requires configuration schema 2')
    if model_ids is not None:
        available_models = training_model_ids(config)
        if stage != 'training':
            raise ValueError('--models is supported only with --stage training')
        if (not isinstance(model_ids, list) or not model_ids
                or any(not isinstance(model, str) for model in model_ids)
                or len(model_ids) != len(set(model_ids))
                or any(model not in available_models for model in model_ids)):
            raise ValueError('--models must contain distinct configured training model IDs')
        selected_models = list(model_ids)
    else:
        selected_models = None
    state = None
    if refresh_sdk:
        if stage not in ('training', 'encoder-geometry'):
            raise ValueError('--refresh-sdk requires training or encoder-geometry')
        if stage != 'encoder-geometry' or config.get('evaluation', {}).get('experiment_manifest_sha256') is None:
            state = load_state(config, _allow_stale_sdk=True)
        if stage == 'training' and state['waiting'] and state['waiting']['stage'] != 'training':
            raise ValueError('--refresh-sdk cannot replace a pending non-training job')
        if (stage == 'training' and selected_models is not None and state['waiting']
                and state['waiting']['model_id'] not in selected_models):
            raise ValueError('--models must include the pending training model when refreshing the SDK')
    if stage == "encoder-geometry":
        return generate_encoder_notebooks(config, state=state)
    paths = config['paths']
    result = []
    generation = {}
    if stage in ('ready', 'acoustic') and config['acoustic']['existing_bundle'] is None:
        if Path(paths['inventory']).exists():
            result.append(create_job(config, 'acoustic', paths['inventory']))
        elif stage == 'acoustic':
            raise ValueError('prepare the sound inventory before generating its inference notebook')
    experiment = Path(paths['experiments']) / config['experiment_id']
    if stage in ('ready', 'training'):
        if experiment.exists():
            if state is None and config['execution'].get('additional_model_ids'):
                state = load_state(config)
            models = training_model_ids(config) if selected_models is None else selected_models
            for model_id in models:
                if state is not None and 'train:' + model_id in state['completed']:
                    continue
                result.append(create_job(config, 'training', experiment, model_id=model_id, _generation=generation))
        elif stage == 'training':
            raise ValueError('prepare the experiment bundle before generating training notebooks')
    if refresh_sdk:
        refresh_training_sdk(config, state, result)
    if stage in ('ready', 'visualization'):
        for workflow in config['visualization']:
            result.append(create_job(config, 'visualization', None, workflow=workflow))
    return result


def generate_encoder_notebooks(config, *, state=None):
    """Generate the input-pinned encoder geometry notebook without executing it."""
    from .bundles import content_hash
    from .encoder_jobs import encoder_inputs
    from .evaluation.encoder_extraction import load_experiment_manifest
    from .execution import sdk_hashes

    refs, pins = encoder_inputs(config, state)
    experiment = load_experiment_manifest(refs["experiment"], pins["experiment"])
    bert = is_bert(experiment["identity"]["config"])
    sources = sdk_files()
    hashes = sdk_hashes(sources)
    spec = config["encoder_geometry"]
    root = Path(config["paths"]["generated"]) / "notebooks"
    root.mkdir(parents=True, exist_ok=True)
    requirements = ["numpy==2.1.3", "pypinyin==0.55.0", "dimsim==0.2.2",
                    "matplotlib==3.10.8", "pandas==3.1.1", "scipy==1.18.1"]
    if bert:
        requirements += BERT_REQUIREMENTS
    installation = f"REQUIREMENTS = {requirements!r}\n"
    if config["notebooks"]["install_dependencies"]:
        installation += 'import subprocess, sys\nsubprocess.check_call([sys.executable, "-m", "pip", "install", *REQUIREMENTS])\n'
    installation += """from importlib.metadata import version
for requirement in REQUIREMENTS:
    name, expected = requirement.split("==")
    if version(name) != expected:
        raise RuntimeError(f"Required {requirement}")
"""
    sdk = _sdk_bootstrap(sources, hashes)

    notebook_spec = {key: spec[key] for key in ("id", "device", "batch_size", "tolerance")}
    notebook_spec["diagnostics"] = spec.get("diagnostics", False)
    notebook_spec["human_agreement"] = spec.get("human_agreement", False)
    if "contrasts" in spec:
        notebook_spec["contrasts"] = spec["contrasts"]
    settings = (
        f"PINS = {pins!r}\nREFERENCES = {refs!r}\nSPEC = {notebook_spec!r}\n"
        f"SOURCE_SHA256 = {content_hash(hashes)!r}\n"
    )
    settings += f"""RESULTS_ROOT = Path.cwd() / "results"
INPUT_ROOT = Path("/kaggle/input")
ALLOW_EXTRACTION = {spec.get("allow_extraction", False)!r}
FONT_FILES = []
# FONT_FILES = ["/kaggle/input/your-fonts/arial.ttf", "/kaggle/input/your-fonts/arialbd.ttf"]
"""
    if bert:
        settings += '\nimport os\nBERT_SNAPSHOT = ""  # Optional path to a pinned snapshot for offline use.\n'
    execution = 'if BERT_SNAPSHOT:\n    os.environ["PHONETICS_BERT_SNAPSHOT"] = BERT_SNAPSHOT\n' if bert else ''
    execution += """from matplotlib import font_manager
from phonetics.encoder_jobs import run_encoder_workflow

for filename in FONT_FILES:
    font_file = Path(filename).resolve(strict=True)
    if font_manager.FontProperties(fname=str(font_file)).get_name() != "Arial":
        raise ValueError(f"Expected an Arial font file: {font_file}")
    font_manager.fontManager.addfont(str(font_file))

RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(prefix="geometry-", dir=RESULTS_ROOT) as folder:
    temporary = Path(folder)
    spec = {**SPEC, "representations_root": temporary / "hidden-states"}
    result = run_encoder_workflow(
        refs=REFERENCES, pins=PINS, spec=spec,
        reports_root=RESULTS_ROOT / "reports", source_sha256=SOURCE_SHA256,
        allow_execution=ALLOW_EXTRACTION, mount=INPUT_ROOT,
    )
    archive = shutil.make_archive(str(temporary / "report"), "zip", root_dir=result)
    report_zip = Path(archive).replace(result.with_name(result.name + ".zip"))
print(report_zip)
"""
    instructions = (
        "Attach the pinned evaluation, experiment and training bundles. Acoustic control uses experiment targets. Update REFERENCES "
        "if needed; the input manifests must match PINS. Attach any existing "
        "hidden-state exports to reuse. To extract missing exports, enable ALLOW_EXTRACTION "
        "after reviewing the device and inputs. Extraction requires Torch 2.11.0. "
        "Set FONT_FILES when Arial is supplied as an input dataset. The notebook saves the report "
        "as a ZIP and removes temporary hidden states when the computation ends."
    )
    if bert:
        instructions += " BERT downloads pinned tokenizer/config files; the pretrained source also requires pinned model.safetensors. Pretrained vectors are extracted once and reused across seed slices without independent-seed SD."
    document = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "source_sha256": hashes, "input_manifest_sha256": pins},
        "cells": [_cell("markdown", f"# Encoder geometry\n\n{instructions}\n", "overview"),
                  _cell("code", installation, "dependencies"), _cell("code", sdk, "sdk"),
                  _cell("code", settings, "configuration"), _cell("code", execution, "run")],
    }
    identity = {"pins": pins, "sources": hashes, "config": spec,
                "install_dependencies": config["notebooks"]["install_dependencies"]}
    destination = root / f"encoder-geometry-{content_hash(identity)[:16]}.ipynb"
    _write_notebook(destination, document)
    return [{"stage": "encoder-geometry", "notebook": str(destination)}]
