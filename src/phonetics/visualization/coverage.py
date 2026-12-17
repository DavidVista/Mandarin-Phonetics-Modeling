"""Coverage figures using the shared project protocol."""
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .core import apply_style, atomic_layout, export_figure, fit_atomic_content, shared_legend
from ..bundles import content_hash


def render_coverage(output, rows, protocol, provenance):
    for measure, points in [('occurrences', (1, 11, 21, 51, 101)),
                            ('characters', (1, 2, 3, 5, 10))]:
        figure_id = 'coverage_' + measure
        spec = protocol.figure(figure_id)
        data = [r for r in rows if r['measure'] == measure]
        with plt.rc_context():
            apply_style(protocol)
            fig, ax, _ = atomic_layout(protocol, legend_rows=1)
            try:
                for index, (key, semantic_id) in enumerate([
                        ('syllable_percent', 'coverage_syllables'),
                        ('occurrence_percent', 'coverage_occurrences')]):
                    semantic = protocol.registry['semantics'][semantic_id]
                    ax.step([r['minimum'] for r in data], [r[key] for r in data],
                            where='post', label=semantic['label'], color=semantic['color'],
                            linestyle=semantic['linestyle'])
                    for threshold in points:
                        if threshold > len(data):
                            continue
                        value = data[threshold - 1][key]
                        ax.plot(threshold, value, marker=semantic['marker'], color=semantic['color'])
                        # Offset the coincident 100% labels in opposite directions.
                        ax.annotate(f'{value:.2f}%', (threshold, value),
                                    xytext=(3 if threshold == 1 else 0, 8 if index else -14),
                                    textcoords='offset points',
                                    ha='left' if threshold == 1 else 'center',
                                    color=semantic['color'],
                                    fontsize=protocol.style['font']['annotation_pt'])
                ax.set_xscale('log')
                ticks = sorted(set([x for x in points if x <= len(data)] + [len(data)]))
                ax.set_xticks(ticks)
                ax.set_xticklabels([str(x) for x in ticks])
                ax.minorticks_off()
                ax.set_xlim(.85, max(1.2, len(data) * 1.18))
                ax.set_ylim(-3, 112)
                ax.yaxis.set_major_formatter(PercentFormatter(100))
                ax.set_xlabel(spec['xlabel'])
                ax.set_ylabel(spec['ylabel'])
                shared_legend(fig, [ax], protocol)
                fig._phonetics_resolution = dict(measure=measure, minimum_policy='>=',
                                                 key_thresholds=list(points), rows=data)
                fit_atomic_content(fig, protocol)
                export_figure(fig, output, 'coverage-' + measure, figure_id, protocol,
                              scientific_provenance=dict(provenance, source_digest=content_hash(provenance)))
            finally:
                plt.close(fig)
