"""Config-driven adapters for existing artifact-only research workflows."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil

from .artifacts import sha256_file, write_json, safe_artifact
from .bundles import content_hash, seal_bundle, staging_directory, validate_bundle

PATH_FIELDS = {
    'dimsim-distribution': {'evaluation_root'},
    'dimsim-parser-alignment': set(),
    'dimsim-human-agreement': {'input_root'},
    'reference-geometry': {'base_root', 'zh_cn_root', 'evaluation_root'},
    'training-visualization': set(),
    'training-report': set(),
    'evaluation-visualization': {'anchor_q_output', 'dimsim_output', 'random_control_output', 'bundle_path'},
}
PARAMETERS = {
    'dimsim-distribution': set(),
    'dimsim-parser-alignment': {'seed', 'bootstrap_replicates', 'confidence', 'atol', 'rtol'},
    'reference-geometry': {'tolerance', 'base_manifest_sha256', 'base_model', 'human_agreement'},
    'dimsim-human-agreement': {'source_sha256'},
    'training-visualization': {'training_runs', 'summary_run_id', 'mode'},
    'training-report': {'training_runs'},
    'evaluation-visualization': {'derived_run_ids', 'derived_mode'},
}


def _path_fields(name, parameters):
    if name == 'dimsim-parser-alignment':
        paths = {'evaluation_root', 'experiment_root'} & parameters.keys()
        if len(paths) != 1:
            raise ValueError('parser alignment requires exactly one evaluation or experiment path')
        return paths
    return PATH_FIELDS[name]


def resolve_parameters(name, parameters, resolve):
    paths = _path_fields(name, parameters)
    allowed = paths | PARAMETERS[name]
    if set(parameters) - allowed or not paths <= set(parameters):
        raise ValueError(f'invalid {name} parameters; allowed keys: {sorted(allowed)}')
    result = copy.deepcopy(parameters)
    if name == 'reference-geometry' and type(result.get('human_agreement', False)) is not bool:
        raise ValueError('reference human_agreement must be a boolean')
    if name == 'dimsim-human-agreement':
        from .evaluation.geometry_bundle import _manifest_pin
        _manifest_pin(result.get('source_sha256'))
    if name == 'reference-geometry' and 'base_model' in result:
        from .preparation.config import validate_model_config
        result['base_model'] = validate_model_config(result['base_model'])
        model = result['base_model']
        if (model['id'], model['padding'], model['pooling']) != ('facebook/wav2vec2-base', 'none', 'mean_all'):
            raise ValueError('reference base_model requires wav2vec2-base, no padding, and mean_all pooling')
    for key in paths:
        result[key] = resolve(result[key])
    if name == 'reference-geometry' and 'base_model' in result:
        base, zh_cn = (Path(result[key]) for key in ('base_root', 'zh_cn_root'))
        if base.is_relative_to(zh_cn) or zh_cn.is_relative_to(base):
            raise ValueError('reference and training acoustic targets require separate directories')
    if name == 'training-visualization':
        if set(result) != allowed or result['mode'] not in ('prepare', 'reuse'):
            raise ValueError('training visualization requires training_runs, summary_run_id and mode')
        if result['mode'] == 'reuse':
            raise ValueError('config-driven training visualization currently supports prepare; use the SDK for explicit summary reuse')
        from .execution import safe_id
        safe_id(result['summary_run_id'])
    if name in ('training-visualization', 'training-report'):
        runs = result.get('training_runs')
        if not isinstance(runs, dict):
            raise ValueError('training_runs must map model IDs to explicit run directories')
        if name == 'training-report':
            from .objectives import canonical_model_id
            if not runs or any(canonical_model_id(model) != model for model in runs):
                raise ValueError('training report requires canonical model IDs')
        result['training_runs'] = {key: resolve(value) for key, value in runs.items()}
    if name == 'evaluation-visualization':
        if not {'derived_run_ids', 'derived_mode'} <= set(result) or result['derived_mode'] != 'prepare':
            raise ValueError('config-driven evaluation visualization requires explicit derived_run_ids and prepare mode')
        if not isinstance(result['derived_run_ids'], dict) or set(result['derived_run_ids']) != {'interpretation', 'presentation_data'}:
            raise ValueError('derived_run_ids requires interpretation and presentation_data')
        from .execution import safe_id
        for value in result['derived_run_ids'].values():
            safe_id(value)
    return result


def _inputs(workflow):
    params = workflow['parameters']
    result = {k: params[k] for k in sorted(_path_fields(workflow['workflow'], params))}
    if workflow['workflow'] in ('training-visualization', 'training-report'):
        result.update({'training:' + k: p for k, p in params['training_runs'].items()})
    return result


def workflow_contract(workflow):
    """Canonicalize only input locations; preserve every other configured value."""
    result = copy.deepcopy(workflow)
    try:
        name = result['workflow']
        params = result['parameters']
        for field in _path_fields(name, params):
            if not isinstance(params[field], str) or not params[field]:
                raise ValueError('workflow input locations must be nonempty strings')
            params[field] = {'input': field}
        if name in ('training-visualization', 'training-report'):
            if not isinstance(params['training_runs'], dict) or any(not isinstance(p, str) or not p for p in params['training_runs'].values()):
                raise ValueError('training input locations must be a path mapping')
            params['training_runs'] = {model: {'input': 'training:' + model} for model in params['training_runs']}
    except (KeyError, TypeError) as exc:
        raise ValueError('invalid workflow result specification') from exc
    return result


def _verify_files(root):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    artifacts = manifest.get('artifacts')
    if isinstance(artifacts, list):
        artifacts = {r['path']: r['sha256'] for r in artifacts}
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError('workflow input has no authenticated artifacts')
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob('*')):
        raise ValueError('workflow inputs must not contain symlinks')
    for name, digest in artifacts.items():
        # Rendering training logs does not require checkpoint tensor files.
        if manifest.get('run_type') == 'training_run' and Path(name).name not in {'summary.json', 'history.json'}:
            continue
        if sha256_file(safe_artifact(root, name)) != digest:
            raise ValueError('workflow input artifact checksum mismatch')
    return manifest


def workflow_pins(workflow):
    pins = {}
    for name, path in _inputs(workflow).items():
        if workflow['workflow'] == 'dimsim-human-agreement':
            from .research.dimsim_human_agreement import read_human_source
            _, pin = read_human_source(Path(path), workflow['parameters']['source_sha256'])
            pins[name] = pin
            continue
        if workflow['workflow'] == 'reference-geometry' and name == 'base_root':
            manifest_path = Path(path) / 'manifest.json'
            if not manifest_path.is_file():
                raise ValueError(f'Base embedding bundle is missing at {path}; supply a bundle with padding=none before running the report')
            expected = workflow['parameters'].get('base_manifest_sha256')
            if expected is not None and sha256_file(manifest_path) != expected:
                raise ValueError(f'Base embedding manifest SHA256 mismatch at {path}')
            metadata = json.loads(manifest_path.read_text(encoding='utf-8'))
            if metadata.get('identity', metadata).get('model', {}).get('padding') != 'none':
                raise ValueError(f'Base embedding bundle at {path} requires padding=none')
        manifest = _verify_files(path)
        if manifest.get('bundle_type') == 'character_experiment' and (workflow['workflow'], name) != (
                'dimsim-parser-alignment', 'experiment_root'):
            raise ValueError('existing research workflows do not accept character experiment bundles; character evaluation is separate')
        pins[name] = sha256_file(Path(path) / 'manifest.json')
    return pins


def package_workflow(workflow, destination):
    workflow_pins(workflow)
    from .execution import _copy_tree, preflight_copy, safe_id
    preflight_copy(_inputs(workflow).values(), destination)
    copied = copy.deepcopy(workflow)
    for index, (name, path) in enumerate(_inputs(workflow).items()):
        relative = f'inputs/{index}'
        if name.startswith('training:'):
            model = safe_id(name.split(':', 1)[1])
            relative = f'inputs/{model}/{safe_id(Path(path).name)}'
            _copy_tree(path, Path(destination) / relative, ignore=shutil.ignore_patterns('*.pt', 'events.jsonl'))
        else:
            _copy_tree(path, Path(destination) / relative)
        if name.startswith('training:'):
            copied['parameters']['training_runs'][name.split(':', 1)[1]] = relative
        else:
            copied['parameters'][name] = relative
    write_json(Path(destination) / 'workflow.json', copied)


def _dispatch(workflow, project_root, pins):
    from .execution import sdk_hashes
    name = workflow['workflow']
    params = copy.deepcopy(workflow['parameters'])
    if name == 'training-report':
        from .evaluation.encoder_extraction import pinned_bytes
        from .visualization.training_curves import render_training_curves

        lines = ['# Training report', '']
        curves = {}
        selected_epochs = {}
        expected_population = None
        for model, directory in params['training_runs'].items():
            root = Path(directory)
            manifest = json.loads(pinned_bytes(root, 'manifest.json', pins['training:' + model]))
            if (manifest.get('run_type'), manifest.get('status'), manifest.get('model_id')) != ('training_run', 'complete', model):
                raise ValueError(f'invalid completed training run for {model}')
            experiment = manifest.get('experiment_id')
            experiment_pin = manifest.get('experiment_hashes', {}).get('manifest.json')
            seeds = manifest.get('seeds')
            if (not isinstance(experiment, str) or not experiment or not isinstance(experiment_pin, str)
                    or not experiment_pin or not isinstance(seeds, list) or not seeds
                    or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds)):
                raise ValueError(f'invalid training experiment or seeds for {model}')
            population = (experiment, experiment_pin, frozenset(seeds))
            if expected_population is None:
                expected_population = population
            elif population != expected_population:
                raise ValueError('training report requires the same experiment and seed set across runs')
            artifacts = manifest['artifacts']
            if 'summary.json' not in artifacts:
                raise ValueError(f'invalid training summary for {model}')
            summary = json.loads(pinned_bytes(root, 'summary.json', artifacts['summary.json']))
            results = summary.get('seed_results')
            if (summary.get('status') != 'complete' or not isinstance(results, list)
                    or sorted(row['seed'] for row in results) != sorted(seeds)):
                raise ValueError(f'invalid training summary for {model}')
            lines.extend([f'## {model}', '', '| Seed | Metric | Test value |', '| ---: | --- | ---: |'])
            for seed in results:
                lines.extend(f'| {seed["seed"]} | {metric} | {value:.6g} |'
                             for metric, value in sorted(seed['test_metrics'].items()))
            lines.append('')
            histories = {}
            for seed in seeds:
                history = f'seed-{seed}/history.json'
                if history in artifacts:
                    histories[seed] = json.loads(pinned_bytes(root, history, artifacts[history]))['epochs']
            if histories:
                if set(histories) != set(seeds):
                    raise ValueError(f'incomplete training histories for {model}')
                curves[model] = histories
                selected_epochs[model] = {row['seed']: row['best_epoch'] for row in results if 'best_epoch' in row}
        report = project_root / 'report.md'
        if curves:
            if set(curves) != set(params['training_runs']):
                raise ValueError('training histories must cover every reported model')
            outputs = render_training_curves(curves, project_root / 'learning-curves.png', selected_epochs)
            lines.extend(['## Learning curves', '', *(f'- [{path.stem}]({path.name})' for path in outputs), ''])
        report.write_text('\n'.join(lines), encoding='utf-8')
        return report
    if name == 'dimsim-human-agreement':
        from .research.dimsim_human_agreement import run_human_agreement
        return run_human_agreement(params['input_root'], project_root / 'human-agreement',
                                   expected_source_sha256=pins['input_root'])
    if name in ('dimsim-distribution', 'dimsim-parser-alignment'):
        for key in _path_fields(name, params):
            params[key] = Path(params[key])
            pin_name = key.removesuffix('_root') + '_manifest_sha256'
            params[pin_name] = pins[key]
        if name == 'dimsim-distribution':
            from .research.dimsim_distribution import DimsimDistributionConfig as Config, run_dimsim_distribution as run
        else:
            from .research.dimsim_parser_alignment import DimsimParserAlignmentConfig as Config, run_dimsim_parser_alignment as run
        return run(Config(project_root=Path(project_root), run_id=workflow['id'], **params))
    sources = sdk_hashes()
    params.update(source_hashes=sources, source_digest=content_hash(sources))
    if name == 'training-visualization':
        from .visualization.training import run_training_visualization
        params['training_runs'] = {model: {'path': path, 'manifest_sha256': sha256_file(Path(path) / 'manifest.json')}
                                   for model, path in params['training_runs'].items()}
        return run_training_visualization(project_root, workflow['id'], **params)
    from .visualization.evaluation_workflow import run_complete_evaluation_report
    params['bundle_manifest_sha256'] = sha256_file(Path(params['bundle_path']) / 'manifest.json')
    return run_complete_evaluation_report(project_root, workflow['id'], **params)


def validate_workflow_result(path):
    return validate_bundle(path, 'workflow_result')


def run_workflow(workflow, output_root, *, expected_input_pins=None):
    from .execution import sdk_hashes
    pins = workflow_pins(workflow)
    if expected_input_pins is not None and any(pins.get(key) != value for key, value in expected_input_pins.items()):
        raise ValueError('workflow inputs differ from completed pipeline stages')
    identity = {'workflow': workflow, 'input_pins': pins, 'source_sha256': content_hash(sdk_hashes())}
    target = Path(output_root) / workflow['id']
    for path in _inputs(workflow).values():
        if Path(path).resolve() == target.resolve() or Path(path).resolve() in target.resolve().parents:
            raise ValueError('workflow output must be outside input directories')
    if target.exists():
        validate_bundle(target, 'workflow_result', identity=identity)
        return target
    with staging_directory(target) as temporary:
        # Existing APIs write several related immutable outputs under outputs/.
        if workflow['workflow'] == 'reference-geometry':
            from .research.reference_geometry import run_reference_geometry
            run_reference_geometry(temporary, workflow['parameters'], pins)
        else:
            _dispatch(workflow, temporary, pins)
        seal_bundle(temporary, 'workflow_result', identity)
    return target


def run_packaged_workflow(job_root, destination):
    root = Path(job_root)
    workflow = json.loads((root / 'workflow.json').read_text(encoding='utf-8'))
    workflow['parameters'] = resolve_parameters(workflow['workflow'], workflow['parameters'],
                                                lambda p: str(safe_artifact(root, p)))
    result = run_workflow(workflow, Path(destination).parent / 'workflow-output')
    shutil.move(str(result), destination)
    (Path(destination).parent / 'workflow-output').rmdir()
