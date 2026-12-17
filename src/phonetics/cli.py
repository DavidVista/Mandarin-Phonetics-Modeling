"""Command-line entry point for reproducible data preparation and training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zipfile


def _print_progress(message):
    print(message, file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="phonetics")
    commands = parser.add_subparsers(dest="command", required=True)
    coverage = commands.add_parser('coverage-report', help='Report syllable coverage from a pinned evaluation bundle')
    coverage.add_argument('--input', required=True, help='Evaluation bundle directory')
    coverage.add_argument('--manifest-sha256', required=True, help='SHA256 of the input manifest')
    coverage.add_argument('--output', required=True, help='New report directory; existing destinations are refused')
    coverage.add_argument('--font-scale', type=float, default=1.0)
    figures = commands.add_parser('render-figures', help='Render atomic PNG/EPS figures from saved artifacts')
    figures.add_argument('--config', required=True, help='Rendering TOML configuration')
    figures.add_argument('--input-root')
    figures.add_argument('--output-root')
    figures.add_argument('--font-scale', type=float)
    figures.add_argument('--panel-width-mm', type=float)
    figures.add_argument('--panel-aspect', type=float)
    figures.add_argument('--set-style', action='append', default=[], metavar='KEY=VALUE')
    figures.add_argument('--only', help='Comma-separated figure request IDs')
    figures.add_argument('--overwrite', action='store_true', default=None)
    download = commands.add_parser("download-sounds", help="Download and verify the official Mandarin archive")
    download.add_argument("--output", required=True, help="Source bundle directory; existing content must match the source pin")
    download.add_argument("--timeout", type=float, default=60, help="Network read timeout in seconds")
    run = commands.add_parser('run', help='Run or resume the configured pipeline; stop at notebook handoffs')
    run.add_argument('--config', required=True)
    run.add_argument('--through', choices=('experiment', 'training', 'analysis', 'visualization'), default='visualization')
    run.add_argument('--allow-inference', action='store_true')
    run.add_argument('--allow-training', action='store_true')
    run.add_argument('--extend-training', action='store_true',
                     help='Add configured objectives to an existing completed training inventory')
    generate = commands.add_parser('generate-notebooks', help='Generate notebooks and portable input jobs from one config')
    generate.add_argument('--config', required=True)
    generate.add_argument('--stage', choices=('ready', 'acoustic', 'training', 'visualization', 'encoder-geometry'), default='ready')
    generate.add_argument('--models', nargs='+', metavar='MODEL_ID',
                          help='For training, generate only the selected model IDs')
    generate.add_argument('--refresh-sdk', action='store_true',
                          help='Use the current SDK for geometry or replace the pending training notebook')
    extraction = commands.add_parser("extract-hidden-states", help="Export one encoder model over its configured seeds")
    extraction.add_argument("--config", required=True)
    extraction.add_argument("--model", required=True)
    extraction.add_argument("--allow-execution", action="store_true")
    hidden = commands.add_parser("import-hidden-states", help="Verify and import an extracted hidden-state bundle")
    hidden.add_argument("--config", required=True)
    hidden.add_argument("--model", required=True)
    hidden.add_argument("--result", required=True)
    receive = commands.add_parser('import-result', help='Verify and import the pending notebook result')
    receive.add_argument('--config', required=True)
    receive.add_argument('--result', required=True, help='Extracted result directory containing receipt.json and manifest.json')
    register = commands.add_parser('register-job', help='Register a generated training job for notebook result import')
    register.add_argument('--config', required=True)
    register.add_argument('--job', required=True, help='Generated job directory containing job.json and manifest.json')
    workflow = commands.add_parser('workflow', help='Run one configured report or visualization locally')
    workflow.add_argument('--config', required=True)
    workflow.add_argument('--id', required=True)
    workflow.add_argument('--allow-execution', action='store_true', help='Allow extraction for missing encoder exports')
    evaluation = commands.add_parser("prepare-evaluation", help="Build the evaluation bundle from a pinned common test split")
    evaluation.add_argument("--config", required=True)
    execute = commands.add_parser('execute-job', help='Execute a portable job using its exact SDK')
    execute.add_argument('--job', required=True)
    execute.add_argument('--output', required=True)
    execute.add_argument('--allow-execution', action='store_true')
    for stage in ("export-corpus", "prepare-inventory", "prepare-corpus", "prepare-embeddings",
                  "prepare-data", "prepare-experiment", "prepare"):
        command = commands.add_parser(stage, help=f"Run the {stage} stage using a pinned configuration")
        command.add_argument("--config", required=True, help="JSON configuration; paths resolve relative to this file")
        command.add_argument("--allow-inference", action="store_true", help="Explicitly enable acoustic model inference")
    train = commands.add_parser("train", help="Train one objective over the configured seeds")
    train.add_argument("--experiment", required=True)
    train.add_argument("--manifest-sha256", required=True)
    train.add_argument("--model", required=True)
    train.add_argument("--device", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--run-id")
    train.add_argument("--allow-training", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == 'coverage-report':
            from .research.coverage import publish_coverage
            path = publish_coverage(args.input, args.manifest_sha256, args.output,
                                    font_scale=args.font_scale)
            print(json.dumps({'path': str(path)}))
        elif args.command == 'render-figures':
            from .visualization.config import parse_style_settings, render_from_config
            style = parse_style_settings(args.set_style)
            for key in ('font_scale', 'panel_width_mm', 'panel_aspect'):
                if getattr(args, key) is not None:
                    style[key] = getattr(args, key)
            result = render_from_config(args.config, input_root=args.input_root, output_root=args.output_root,
                                        style_overrides=style, only=None if args.only is None else args.only.split(','),
                                        overwrite=args.overwrite)
            print(json.dumps(result, sort_keys=True))
        elif args.command in ("extract-hidden-states", "import-hidden-states"):
            from .pipeline import load_config
            from .encoder_jobs import extract_configured, import_hidden_states
            config = load_config(args.config)
            if args.command == "extract-hidden-states":
                path = extract_configured(config, args.model, allow_execution=args.allow_execution)
            else:
                path = import_hidden_states(config, args.model, args.result)
            print(json.dumps({"path": str(path)}))
        elif args.command in ('run', 'generate-notebooks', 'register-job', 'import-result', 'workflow'):
            from .pipeline import load_config
            config = load_config(args.config)
            if args.command == 'run':
                from .execution import run_pipeline
                result = run_pipeline(config, through=args.through, allow_inference=args.allow_inference,
                                      allow_training=args.allow_training, extend_training=args.extend_training,
                                      progress=_print_progress)
                if result['status'] in ('waiting', 'notebook-ready'):
                    stage = result.get('reference_id') or result.get('model_id') or result['stage']
                    _print_progress(f"Notebook ready for {stage}: {result['notebook']}")
            elif args.command == 'generate-notebooks':
                from .notebooks import generate_notebooks
                result = {'jobs': generate_notebooks(config, stage=args.stage, refresh_sdk=args.refresh_sdk,
                                                     model_ids=args.models)}
            elif args.command == 'register-job':
                from .execution import register_pending_job
                pending = register_pending_job(config, args.job)
                _print_progress(f"Registered pending notebook job: {pending['model_id']}")
                result = {'pending': pending, 'status': 'registered'}
            elif args.command == 'import-result':
                from .execution import _progress_step, import_result
                with _progress_step(_print_progress, 'Verify and import notebook result'):
                    path = import_result(config, args.result)
                _print_progress(f'Imported result: {path}')
                result = {'path': str(path), 'status': 'imported'}
            else:
                if args.id == config.get("encoder_geometry", {}).get("id"):
                    from .encoder_jobs import run_configured_report
                    path = run_configured_report(config, allow_execution=args.allow_execution)
                    print(json.dumps({"path": str(path)}))
                    return 0
                from .workflows import run_workflow
                jobs = [w for group in ('analysis', 'visualization') for w in config[group] if w['id'] == args.id]
                if len(jobs) != 1:
                    raise ValueError('select exactly one configured workflow ID')
                result = {'path': str(run_workflow(jobs[0], config['paths']['reports']))}
            print(json.dumps(result, sort_keys=True))
        elif args.command == 'execute-job':
            from .execution import execute_job
            print(json.dumps({'path': str(execute_job(args.job, args.output, allow_execution=args.allow_execution))}))
        elif args.command == "download-sounds":
            from .source_preparation.download import download_sounds, CHINESE_LESSONS_URL, CHINESE_LESSONS_SHA256
            path = download_sounds(args.output, timeout=args.timeout)
            print(json.dumps({"path": str(path), "url": CHINESE_LESSONS_URL,
                              "sha256": CHINESE_LESSONS_SHA256}, sort_keys=True))
        elif args.command == "train":
            if not args.allow_training:
                raise PermissionError("training requires --allow-training after reviewing inputs and device")
            from .training import train_experiment
            result = train_experiment(Path(args.experiment), model_id=args.model, device=args.device,
                                      runs_root=Path(args.output), run_id=args.run_id,
                                      expected_manifest_sha256=args.manifest_sha256)
            print(json.dumps({"path": str(result["run_dir"]), "status": result["manifest"]["status"]}))
        else:
            from .pipeline import load_config, run_stage
            path = run_stage(load_config(args.config), args.command, allow_inference=getattr(args, "allow_inference", False))
            print(json.dumps({"path": str(path), "stage": args.command}, sort_keys=True))
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Error: {exc}\n")
    return 0
