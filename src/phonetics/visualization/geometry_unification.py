"""Shared renderers for a one-input or multi-input numerical geometry report."""
from html import escape
from pathlib import Path

import numpy as np

from ..artifacts import write_json
from ..bundles import content_hash
from .geometry_summaries import add_agreement_table, write_csv
from .reference_geometry import _REFERENCE_STYLE


def _page(path, title, content):
    path.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>' + escape(title)
        + '</title><style>' + _REFERENCE_STYLE + '</style><body><h1>' + escape(title)
        + '</h1>' + content + '</body></html>', encoding='utf-8')


def _table(rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    return '<table><tr>' + ''.join('<th>'+escape(k)+'</th>' for k in fields) + '</tr>' + ''.join(
        '<tr>'+''.join('<td>'+escape('—' if row.get(k) is None else str(row.get(k, '')))
                       + '</td>' for k in fields)+'</tr>' for row in rows)+'</table>'


def publish(root, records, summary, paired, paired_summary, products, missing, identity, references=(), bundles=()):
    """Render saved numerical observations using the existing style and registry."""
    from ..research.geometry_unification import FIXED, _matrix_contract
    from ..evaluation.reference_geometry import component_masks
    from .pipeline import render_report_figures
    root = Path(root)
    (root/'tables').mkdir()
    write_json(root/'definitions.json', identity['definitions'])
    write_json(root/'provenance.json', identity)
    for name, rows in (('seedwise', records), ('summary', summary), ('paired_seedwise', paired),
                       ('paired_summary', paired_summary), ('missing', missing)):
        write_csv(root/f'tables/{name}.csv', rows)
    content = ''.join('<p>'+escape(v)+'</p>' for v in identity['definitions'].values())
    content += '<p>Different populations and protocols are shown in separate panels. No population intersection is inferred.</p>'
    content += '<p>'+' · '.join(f'<a href="tables/{name}.csv">{name}</a>' for name in
        ('seedwise', 'summary', 'paired_seedwise', 'paired_summary', 'missing'))+'</p>'
    for panel, tables in sorted(products.items()):
        destination = root/panel
        for name in ('tables', 'data', 'views', 'figures'):
            (destination/name).mkdir(parents=True, exist_ok=True)
        selected = [r for r in records if panel == r['architecture']+'-'+r['protocol'][:12]]
        panel_summary = [r for r in summary if panel == r['architecture']+'-'+r['protocol'][:12]]
        matching = [b for b in bundles if panel == b['architecture']+'-'+b['protocol'][:12]]
        inventory = matching[0]['inventory']
        for name, data in tables.items():
            # Keep every source row in an authenticated long table, even where
            # the standard figure contract needs a deduplicated projection.
            write_csv(destination/f'tables/{name}_sources.csv', data)
            unique = {}
            for row in data:
                value = {k: v for k, v in row.items() if k != 'source_manifest_sha256'}
                unique[content_hash(value)] = value
            write_csv(destination/f'tables/{name}.csv', list(unique.values()))
        models = sorted({r['system'] for r in selected if r['checkpoint'] is not None})
        systems = ['DIMSIM', *models]
        seeds_by_system = {s: sorted({r['seed'] for r in selected if r['system'] == s})
                           for s in {r['system'] for r in selected}}
        seeds = sorted({r['seed'] for r in selected})
        config = dict(models=models, systems=systems, seeds=seeds, seeds_by_system=seeds_by_system,
                      style_overrides=identity['config'].get('style_overrides', {}),
                      figure_layout=identity['config'].get('figure_layout', {}),
                      deterministic_sources=sorted(FIXED), tolerance=matching[0]['identity']['tolerance'])
        write_json(destination/'config.json', config)
        write_json(destination/'data/inventory.json', inventory)
        agreement = [r for r in selected if r['product'] == 'agreement']
        properties = [r for r in selected if r['product'] == 'properties']
        for name, data in (('agreement_summary_seedwise', agreement),
                           ('representation_properties_seedwise', properties)):
            write_csv(destination/f'tables/{name}.csv', data)
        # Matrices are reconciled independently of table duplicates. A duplicate
        # observation with differing matrices must never win by input order.
        matrices = {}
        for bundle in matching:
            for seed in bundle['identity']['seeds']:
                names, values = _matrix_contract(bundle['root'], bundle['manifest'], bundle['inventory'], seed)
                for name, value in zip(names, values, strict=True):
                    key = name, seed
                    if key in matrices and not np.array_equal(matrices[key], value, equal_nan=True):
                        raise ValueError(f'Conflicting saved matrices: {panel}/{name}/{seed}')
                    matrices[key] = value
        averages = np.stack([np.mean([m for (name, seed), m in matrices.items() if name == s], axis=0)
                             for s in systems])
        # Static maps need only ordering and reference ranks. Re-evaluating all
        # triples on the mean matrix would not supply any published estimator.
        maps = dict(masks=component_masks(inventory['components']),
            component_order=np.asarray(sorted(range(len(inventory['labels'])),
                key=lambda i: (tuple(inventory['components'][i]), inventory['labels'][i]))),
            neighborhood=np.argsort(averages[0], axis=1, kind='stable'))
        np.savez_compressed(destination/'data/across-seeds.npz', distances=averages, **maps)
        page = destination/'encoder_geometry.html'
        links = '<p>'+' · '.join(f'<a href="tables/{escape(name)}.csv">{escape(name)}</a>'
                    for name in sorted(tables) if name != 'full_match_gains')+'</p>'
        notes = ''.join('<p>'+escape(v)+'</p>' for v in identity['definitions'].values())
        _page(page, panel, notes+links)
        aggregate = [r for r in panel_summary if r['product'] == 'agreement']
        comparison_systems = sorted({r['system'] for r in agreement})
        add_agreement_table(page, aggregate, comparison_systems)
        text = page.read_text(encoding='utf-8')
        full_match = ('<section><h2>Full Match and homophony</h2><p>'
            '<a href="tables/diagnostic_full_match.csv">Seedwise Full Match estimates and support</a>. '
            'Core homophony summaries are listed under representation properties.</p></section>'
            if 'diagnostic_full_match' in tables else
            '<section><h2>Full Match and homophony</h2><p>Occurrence-level estimates are unavailable.</p></section>')
        page.write_text(text.replace('</body>', full_match+'</body>'), encoding='utf-8')
        for product in ('component_gains', 'mask_profiles', 'mask_summary', 'shared_character_residual',
                        'polyphony_summary', 'properties', 'human_agreement'):
            rows = [r for r in panel_summary if r['product'] == product]
            text = page.read_text(encoding='utf-8')
            title = {'component_gains': 'Component-match distance reduction',
                     'shared_character_residual': 'Residual reduction relative to the mask mean'}.get(product, product.replace('_', ' '))
            section = '<section><h2>'+escape(title)+'</h2>'
            section += _table([{k: v for k, v in r.items() if k not in ('architecture', 'protocol', 'support')}
                               for r in rows]) if rows else '<p>Unavailable; see missing-data diagnostics and source tables.</p>'
            page.write_text(text.replace('</body>', section+'</section></body>'), encoding='utf-8')
        result = render_report_figures(destination, 'geometry', selected[0]['architecture'],
            comparison_models=comparison_systems, fixed_systems=sorted(FIXED),
            provenance=dict(protocol=identity['protocols'][panel], inputs=identity['inputs']))
        write_json(destination/'figures/rendering.json', dict(skipped=result.skipped, omitted_series=result.omitted_series))
        content += '<h2>'+escape(panel)+'</h2><p><a href="'+escape(panel)+'/encoder_geometry.html">Report panel</a></p>'
    for reference in references:
        panel = 'reference-' + reference['protocol'][:12]
        destination = root/panel
        for name in ('tables', 'data', 'figures'):
            (destination/name).mkdir(parents=True, exist_ok=True)
        write_json(destination/'config.json', dict(reference['config'], style_overrides=identity['config'].get('style_overrides', {})))
        write_json(destination/'data/inventory.json', reference['inventory'])
        np.savez_compressed(destination/'data/distances.npz', distances=reference['distances'],
                            systems=reference['config']['systems'])
        np.savez_compressed(destination/'data/map_data.npz', **reference['maps'])
        for name, data in reference['tables'].items():
            write_csv(destination/f'tables/{name}.csv', data)
        rows = [r for r in summary if r['architecture'] == 'reference' and r['protocol'] == reference['protocol']]
        page = destination/'reference_geometry.html'
        notes = ''.join('<p>'+escape(v)+'</p>' for v in identity['definitions'].values())
        links = '<p>'+' · '.join(f'<a href="tables/{name}.csv">{escape(name)}</a>'
                                 for name in reference['tables'])+'</p>'
        _page(page, 'Reference geometry', notes+links)
        # The mismatch row follows wav2vec2 zh-cn in the ordinary summary.
        add_agreement_table(page, [r for r in rows if r['product'] == 'agreement'], reference['config']['systems'])
        text = page.read_text(encoding='utf-8')
        for product in ('component_gains', 'human_agreement'):
            selected = [r for r in rows if r['product'] == product]
            text = text.replace('</body>', '<section><h2>'+escape(product.replace('_', ' '))+'</h2>'
                +_table([{k: v for k, v in r.items() if k not in ('architecture', 'protocol', 'support')}
                         for r in selected])+'</section></body>')
        page.write_text(text, encoding='utf-8')
        render_report_figures(destination, 'reference-geometry', 'reference',
            fixed_systems=reference['config']['systems'], provenance=reference['spec'])
        content += '<h2>Reference geometry</h2><p><a href="'+panel+'/reference_geometry.html">Reference report</a></p>'
    if missing:
        content += '<h2>Missing data and unmatched contrasts</h2>'+_table(missing)
    _page(root/'encoder_geometry.html', 'Encoder geometry', content)
