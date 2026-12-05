"""Publish a sealed human-agreement sidecar from saved encoder distances."""
import argparse
import json
from pathlib import Path
import shutil

from phonetics.artifacts import sha256_file, write_json
from phonetics.bundles import seal_bundle, staging_directory
from phonetics.research.geometry_unification import load_encoder, _matrix_contract
from phonetics.research.human_agreement import POLICY, evaluate, publish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--input', required=True)
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding='utf-8'))
    specs = [s for s in config['inputs'] if s['path'] == args.input]
    if len(specs) != 1:
        raise ValueError('Select exactly one configured manifest-pinned input')
    bundle = load_encoder(specs[0], (config_path.parent/config['base']).resolve())
    identity = bundle['identity']
    rows, pairs = [], []
    for seed in identity['seeds']:
        systems, matrices = _matrix_contract(bundle['root'], bundle['manifest'], bundle['inventory'], seed)
        if systems != ['DIMSIM', 'pretrained-bert', 'syllable-acoustic-lambda-1']:
            raise ValueError('Unexpected BERT S+A matrix system axes')
        print(f'Evaluating seed {seed}: {systems}', flush=True)
        metrics, observations = evaluate(bundle['inventory']['labels'], matrices, systems,
            seed=seed, tolerance=identity['tolerance'])
        rows.extend(metrics)
        pairs.extend(observations)
    target = bundle['root']/'human-agreement-derived'
    provenance = dict(source_manifest_sha256=specs[0]['manifest_sha256'],
        source_artifacts={name: digest for name, digest in bundle['manifest']['artifacts'].items()
                          if name == 'data/inventory.json' or name.startswith('data/seed-')},
        policy=POLICY, tolerance=identity['tolerance'], systems=systems, seeds=identity['seeds'],
        deterministic=['DIMSIM', 'pretrained-bert'],
        implementation_sha256={str(p.relative_to(Path(__file__).resolve().parents[1])): sha256_file(p)
            for p in (Path(__file__).resolve(),
                      Path(__file__).resolve().parents[1]/'src/phonetics/research/human_agreement.py')})
    with staging_directory(target) as stage:
        # publish appends links to parent HTML if present. A private temporary
        # parent prevents any edits to the original sealed report page.
        nested = stage/'human-agreement'
        publish(nested, rows, pairs, systems=systems, seeds=identity['seeds'],
            title='BERT S+A (lambda = 1)', tolerance=identity['tolerance'],
            inputs=provenance, deterministic=['DIMSIM', 'pretrained-bert'])
        for path in nested.iterdir():
            shutil.move(str(path), str(stage/path.name))
        nested.rmdir()
        write_json(stage/'provenance.json', provenance)
        seal_bundle(stage, 'encoder_geometry_human_agreement', provenance)
    print(f'Published {target}', flush=True)


if __name__ == '__main__':
    main()
