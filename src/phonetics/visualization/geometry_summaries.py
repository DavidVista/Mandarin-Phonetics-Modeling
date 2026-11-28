"""Shared radar and representation-property renderers."""
import csv
import html
import json
from pathlib import Path

import numpy as np

from .core import apply_style, export_figure, load_protocol
from .geometry_style import system_color
from .agreement_forests import _label
from ..research.geometry_summaries import AXES


def _check_radar_labels(fig, axes, legend):
    """Check service-zone collisions in display coordinates before export."""
    from .core import VisualizationError
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [t for ax in axes for t in ax.get_xticklabels()]
    boxes = [t.get_window_extent(renderer) for t in labels]
    for i, box in enumerate(boxes):
        if box.overlaps(legend.get_window_extent(renderer)):
            raise VisualizationError('Radar axis label intersects the shared legend')
        if any(box.overlaps(other) for other in boxes[i+1:]):
            raise VisualizationError('Radar axis labels overlap')


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or ['system', 'metric', 'mean', 'sd'])
        writer.writeheader()
        writer.writerows({k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v
                          for k, v in r.items()} for r in rows)


def add_links(page, stems, skipped=()):
    path = Path(page)
    links = ' · '.join(f'<a href="figures/{html.escape(s)}.png">{html.escape(s)}</a>' for s in stems)
    notes = ''.join(f'<p>{html.escape(r["figure"])}: {html.escape(r["reason"])}</p>' for r in skipped)
    content = f'<section><h2>Geometry summaries</h2><p>{links}</p>{notes}</section>'
    text = path.read_text(encoding='utf-8')
    marker = '</body>' if '</body>' in text else '</html>'
    path.write_text(text.replace(marker, content + marker), encoding='utf-8')


def add_agreement_table(page, rows, systems):
    metrics = ['Spearman', *AXES]
    lookup = {(r['system'],r['metric']):r for r in rows}
    table = '<section><h2>DIMSIM agreement</h2><p>Seedwise mean ± sample SD; fixed sources have no training-seed SD.</p>'
    table += '<table><thead><tr><th>System</th>'+''.join(f'<th>{html.escape(m)}</th>' for m in ['Spearman ρ',*AXES])+'</tr></thead><tbody>'
    for system in systems:
        table += '<tr><th>'+html.escape(_label(system))+'</th>'
        for metric in metrics:
            r = lookup[system,metric]
            scale = 1 if metric=='Spearman' else 100
            suffix = '' if metric=='Spearman' else '%'
            fmt = lambda v: f'{v*scale:.3f}' if metric=='Spearman' else f'{v*scale:.1f}'
            value = '—' if r['mean'] is None else fmt(r['mean'])+suffix
            if r['sd'] is not None:
                value += ' ± '+fmt(r['sd'])+suffix
            table += '<td>'+value+'</td>'
        table += '</tr>'
    table += '</tbody></table></section>'
    path = Path(page)
    text = path.read_text(encoding='utf-8')
    marker = '</body>' if '</body>' in text else '</html>'
    path.write_text(text.replace(marker,table+marker),encoding='utf-8')


def _metadata(fig, axes, rows, panels, metrics, limits):
    fig._phonetics_resolution = dict(series=panels, axis_order=list(metrics), axis_limits=limits,
        colors={s: system_color(s) for panel in panels for s in panel},
        labels={s: _label(s) for panel in panels for s in panel},
        panel_bounds=[list(a.get_position().bounds) for a in axes],
        figure_inches=fig.get_size_inches().tolist(), aggregation='mean of seedwise metrics',
        values=rows, interval='sample SD across training seeds; none for fixed sources')


def render_radar(output, stem, panels, rows, *, title, provenance):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    protocol = load_protocol()
    lookup = {(r['system'], r['metric']): r for r in rows}
    series = list(dict.fromkeys(s for panel in panels for s in panel))
    if any((s, m) not in lookup for s in series for m in AXES):
        raise ValueError('Radar series do not match the metric inventory')
    selected = [lookup[s, m] for s in series for m in AXES]
    n = len(panels)
    # Fixed physical polar panels, symmetric margins, growing service zones.
    width = protocol.style['layout']['multi_width_mm'] / 25.4
    side = 2.0
    gap = 1.4 if n == 2 else 0
    table_rows = max(map(len, panels))
    table_h = .23 * (table_rows + 1)
    legend_rows = int(np.ceil(len(series) / 3))
    top = 1.15 + .20 * legend_rows
    bottom = table_h + 1.20
    height = side + top + bottom
    with plt.rc_context():
        apply_style(protocol)
        fig = plt.figure(figsize=(width, height))
        axes = []
        try:
            fig.suptitle(title, y=1-.15/height)
            def series_style(s):
                if s in ('Wav2vec2 base', 'Wav2vec2 zh-cn'):
                    sem = protocol.registry['semantics']['base' if s.endswith('base') else 'zh_cn']
                    return dict(marker=sem['marker'], linestyle=sem['linestyle'])
                return dict(marker='o', linestyle='-')
            handles = [Line2D([], [], color=system_color(s), **series_style(s), mfc='white', label=_label(s)) for s in series]
            legend = fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, 1-.43/height),
                                ncol=min(3, len(series)), frameon=False)
            theta = np.arange(4) * np.pi / 2
            for i, panel in enumerate(panels):
                x = (width - (n*side + (n-1)*gap))/2 + i*(side+gap)
                ax = fig.add_axes([x/width, bottom/height, side/width, side/height], projection='polar')
                axes.append(ax)
                ax.set_theta_zero_location('N')
                ax.set_theta_direction(-1)
                ax.set_ylim(45, 100)
                ax.set_xticks(theta, ['Controlled\nmatch', 'Trade-off', 'Same mask:\n000', 'Same\nmask:\nOthers'])
                ax.tick_params(axis='x', pad=8)
                for label, ha, va in zip(ax.get_xticklabels(),
                                        ['center', 'left', 'center', 'right'],
                                        ['bottom', 'center', 'top', 'center']):
                    label.set_horizontalalignment(ha)
                    label.set_verticalalignment(va)
                ax.set_yticks([50, 75, 100], ['50%', '75%', '100%'])
                ax.set_rlabel_position(35)
                ax.grid(True, color='#ddd7e5', linewidth=.5)
                for s in panel:
                    values = [lookup[s, m]['mean'] for m in AXES]
                    values = [100*v if v is not None else np.nan for v in values]
                    ax.plot(np.r_[theta, theta[0]], np.r_[values, values[0]],
                            color=system_color(s), **series_style(s), mfc='white', markersize=3)
                # Tables span each half of the canvas, independently of polar label bounds.
                tab = fig.add_axes([(i/n)+.015, .56/height, 1/n-.03, table_h/height])
                tab.set(xticks=[], yticks=[])
                tab.axis('off')
                cells = [[_label(s), *['—' if lookup[s, m]['mean'] is None else f"{lookup[s,m]['mean']*100:.1f}" for m in AXES]] for s in panel]
                table = tab.table(cellText=cells, colLabels=['System', 'Controlled', 'Trade-off', '000', 'Others'],
                                  colWidths=[.36,.18,.18,.12,.16], cellLoc='center', bbox=[0,0,1,1])
                table.auto_set_font_size(False)
                table.set_fontsize(6 if n == 2 else 7)
                for cell in table.get_celld().values():
                    cell.set_linewidth(.3)
            fig.text(.5, .18/height, 'Linear scale: 45–100% · Mean agreement (%)\nArea is not an overall quality score.',
                     ha='center', va='bottom', multialignment='center', fontsize=7)
            _metadata(fig, axes, selected, panels, AXES, [45,100])
            fig._phonetics_resolution.update(interval=None, radial_scale='linear', clockwise_from_top=True)
            _check_radar_labels(fig, axes, legend)
            export_figure(fig, output, stem, stem, protocol, scientific_provenance=provenance)
            write_csv(Path(output)/f'{stem}.csv', selected)
        finally:
            plt.close(fig)


def render_properties(output, architecture, models, rows, *, provenance):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter
    protocol = load_protocol()
    width = protocol.style['layout']['multi_width_mm']/25.4
    side = 2.25
    panel_h = side / protocol.style['layout']['panel_aspect']
    gap = .65
    bottom = 1.15
    height = bottom + panel_h + .7
    lookup = {(r['system'],r['metric']):r for r in rows}
    with plt.rc_context():
        apply_style(protocol)
        fig = plt.figure(figsize=(width,height))
        axes = []
        try:
            fig.suptitle(f'Representation properties · {architecture}', y=1-.15/height)
            for i, metric in enumerate(('Homophony','Polyphony')):
                x = (width-2*side-gap)/2+i*(side+gap)
                ax = fig.add_axes([x/width,bottom/height,side/width,panel_h/height])
                axes.append(ax)
                for j, model in enumerate(models):
                    r = lookup[model,metric]
                    if r['mean'] is not None:
                        ax.errorbar(r['mean']*100,j,xerr=None if r['sd'] is None else r['sd']*100,
                                    fmt='o',mfc='white',color=system_color(model),capsize=2,markersize=4)
                ax.set(xlim=(45,100),ylim=(len(models)-.5,-.5),title=metric,
                       yticks=range(len(models)),yticklabels=[_label(s) for s in models] if i==0 else [],
                       xticks=[50,75,100],xlabel='Win rate')
                ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
                ax.tick_params(axis='y', labelsize=7)
            fig.text(.5,.17/height,'Homophones vs one-component differences\nPolyphony: different readings of the same character\nMean ± sample SD across training seeds · Fixed sources have no SD',
                     ha='center',va='bottom',multialignment='center',fontsize=7)
            _metadata(fig,axes,rows,[models,models],['Homophony','Polyphony'],[45,100])
            stem = architecture.lower()+'-homophony-polyphony'
            export_figure(fig,output,stem,'representation_properties',protocol,scientific_provenance=provenance)
            write_csv(Path(output)/f'{stem}.csv',rows)
            return stem
        finally:
            plt.close(fig)
