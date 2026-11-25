"""Stable-colour forest summaries of seedwise encoder agreement metrics."""
from pathlib import Path
import csv
import math

import numpy as np

from .core import apply_style, export_figure, load_protocol
from .geometry_style import system_color

METRICS = ('Spearman', 'Controlled match', 'Trade-off', 'Same mask', 'Same mask 000', 'Same mask others')
MODEL_ORDER = ('syllable', 'components', 'acoustic', 'components-acoustic-lambda-1',
               'components-acoustic-lambda-3', 'components-acoustic-lambda-10',
               'syllable-acoustic-lambda-1', 'pretrained-bert')


def model_order(models):
    return [m for m in MODEL_ORDER if m in models] + sorted(set(models)-set(MODEL_ORDER))


def _label(model):
    if model.startswith('components-acoustic-lambda-'):
        return 'C+A λ=' + model.split('lambda-')[1]
    if model.startswith('syllable-acoustic-lambda-'):
        return 'S+A λ=' + model.split('lambda-')[1]
    return {'syllable':'Syllable', 'components':'Components', 'acoustic':'Acoustic',
            'pretrained-bert':'Pretrained BERT'}.get(model, model)


def primary_scores(summary):
    scores = {}
    for r in summary['pairwise_spearman']:
        scores[r['system'], 'Spearman'] = (r['spearman_mean'], r['spearman_sd'])
    for r in summary['dimsim_agreement']:
        scores[r['system'], r['slice']] = (r['agreement_mean'], r['agreement_sd'])
    for r in summary['same_mask_breakdown']:
        metric = 'Same mask others' if r['scope']=='Same mask excluding 000' else r['scope']
        scores[r['system'], metric] = (r['agreement_mean'], r['agreement_sd'])
    return scores


def human_scores(summary):
    return {(r['system'],r['metric']):(r['mean'],r['sd']) for r in summary if r['sample']=='378'}


def render_forest(output, scores, *, models, architecture, reference, seeds, provenance, support):
    """Intervals show sample SD, never confidence intervals; fixed sources have none."""
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    models = model_order(models)
    if not models or reference not in ('DIMSIM', 'Human'):
        raise ValueError('forest requires models and DIMSIM or Human reference')
    protocol = load_protocol()
    output = Path(output)
    stem = 'human-agreement-forest' if reference=='Human' else 'dimsim-agreement-forest'
    records = []
    with plt.rc_context():
        apply_style(protocol)
        fig, axes = plt.subplots(2,3,figsize=(12,max(6.5,3.2+.46*len(models))))
        fig.subplots_adjust(left=.14,right=.985,top=.82,bottom=.19,wspace=.17,hspace=.58)
        try:
            for k,(axis,metric) in enumerate(zip(axes.flat,METRICS)):
                percent = metric!='Spearman'
                scale = 100 if percent else 1
                bounds = []
                for i,model in enumerate(models):
                    value,sd=scores.get((model,metric),(None,None))
                    fixed=model=='pretrained-bert'
                    sd=None if fixed else sd
                    if value is None:
                        continue
                    if not math.isfinite(value) or (sd is not None and (not math.isfinite(sd) or sd<0)):
                        raise ValueError('invalid forest mean or SD')
                    error = None if sd is None else sd*scale
                    axis.errorbar(value*scale,len(models)-1-i,xerr=error,fmt='o',
                        color=system_color(model),mfc='white',mec=system_color(model),capsize=3,
                        elinewidth=protocol.style['line']['interval_pt'],capthick=.9,markersize=4,zorder=3)
                    bounds.extend(((value-(sd or 0))*scale,(value+(sd or 0))*scale))
                    records.append(dict(system=model,metric=metric,mean=value,sd=sd,
                                        source_type='fixed' if fixed else 'trained'))
                axis.set_ylim(-.65,len(models)-.35)
                axis.set_yticks(range(len(models)))
                axis.set_yticklabels([_label(m) for m in reversed(models)] if k%3==0 else [])
                heading=metric.replace('Same mask 000','Same mask · 000').replace('Same mask others','Same mask · Others')
                axis.set_title('Spearman ρ' if metric=='Spearman' else heading,loc='left',pad=10)
                axis.text(-.05,1.08,chr(97+k),transform=axis.transAxes,ha='right',fontsize=10,fontweight='bold')
                if percent:
                    axis.axvline(50,color='#999999',linestyle=':',linewidth=.7,zorder=0)
                    bounds.append(50)
                benchmark=scores.get(('DIMSIM',metric),(None,None))[0] if reference=='Human' else None
                if benchmark is not None:
                    axis.axvline(benchmark*scale,color='#292330',linestyle='--',linewidth=.8,zorder=1)
                    bounds.append(benchmark*scale)
                low,high=(min(bounds),max(bounds)) if bounds else ((0,100) if percent else (-1,1))
                pad=max((high-low)*.13,1 if percent else .015)
                axis.set_xlim(low-pad,high+pad)
                axis.xaxis.set_major_locator(MaxNLocator(4))
                axis.set_xlabel('Agreement (%)' if percent else 'Spearman ρ')
                axis.grid(False)
                axis.minorticks_off()
            fig.suptitle(f'{architecture} · {reference} agreement',fontsize=14,y=.975)
            fig.text(.5,.91,support,ha='center',fontsize=9,color='#666666')
            fig.text(.14,.10,'Points: seedwise mean. Bars: ±1 sample SD across training seeds; not confidence intervals.',fontsize=8,color='#666666')
            fig.text(.14,.065,'Gray dotted line: 50% neutral agreement (ties receive half credit). Panel axis ranges vary.',fontsize=8,color='#666666')
            fig.text(.14,.03,('Dark dashed line: DIMSIM vs Human. ' if reference=='Human' else '')+
                     'Fixed sources (DIMSIM, pretrained BERT) have no seed SD.',fontsize=8,color='#666666')
            fig._phonetics_resolution = dict(reference=reference,model_order=models,
                model_colors={m:system_color(m) for m in models},metrics=list(METRICS),values=records,
                seeds=list(seeds),interval='sample SD across training seeds; not CI',
                human_sample='378' if reference=='Human' else None,
                axis_limits={m:list(a.get_xlim()) for m,a in zip(METRICS,axes.flat)},
                neutral_line={'value':50,'style':':','color':'#999999'},
                dimsim_benchmark_line=reference=='Human')
            export_figure(fig,output,stem,'encoder_agreement_forest',protocol,scientific_provenance=provenance)
            with (output/(stem+'.csv')).open('w',encoding='utf-8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(records[0]) if records else ['system','metric','mean','sd','source_type'])
                writer.writeheader();writer.writerows(records)
        finally:
            plt.close(fig)
    return stem
