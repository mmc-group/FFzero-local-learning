"""Plots and feature extraction for the main and supplementary experiments.

Run python core/plotting.py --list to see the available commands.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import itertools
import json
import logging
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm, PowerNorm
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent.parent

# Run as `python core/plotting.py`, sys.path[0] is core/, so neither the dotted
# core.* imports nor the sibling runners these figures read their records
# through are reachable. Those runners import their own helpers by bare name,
# so every folder goes on the path, exactly as the runners themselves do.
for _folder in (ROOT, ROOT / 'benchmarks', ROOT / 'regression', ROOT / 'mlp',
                ROOT / 'cnn', ROOT / 'comparison', ROOT / 'onn'):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

# After the bootstrap: run as a script, sys.path[0] is core/, where core.py
# would answer `import core` as a module and hide the package of the same name.
from core.run_paths import run_dir, run_file

# The four ONN solvers, as the ONN figures label and colour them.
STYLES = {'bp_ad': ('BP+AD', '#0072B2', '--'), 'bp_dd': ('BP+DD', '#0072B2', '-'),
          'ff_ad': ('FF+AD', '#D55E00', ':'), 'ff_dd': ('FFzero (FF+DD)', '#D55E00', '-')}

# Ten class colours, shared by the feature scatters.
CLASS_COLORS = ['#00CFFF', '#FF00FF', '#4040FF', '#FFD43B', '#228B22',
                '#FF3030', '#FF8060', '#C99528', '#FF69B4', '#C080FF']

# Applied inside each figure, never at import: importing this module must not
# change matplotlib state for a runner that imports it and draws nothing.
PAPER_RC = {'font.family': 'DejaVu Sans', 'font.size': 15, 'axes.labelsize': 15,
            'axes.titlesize': 15, 'xtick.labelsize': 13, 'ytick.labelsize': 13,
            'legend.fontsize': 13, 'pdf.fonttype': 42, 'svg.fonttype': 'none'}

# Where every runner writes its records, and what the SI figures read.
BASE = ROOT / 'results/experiments'

# Most SI figures land beside the records they read, under results/experiments.
# The assembled SI panels, which used to go to a plot/ folder outside the
# repository, land here instead.
FIGURES_OUT = ROOT / 'results/figures'

# The SI figure bodies name the class palette COLORS.
COLORS = CLASS_COLORS


# ---------------------------------------------------------------- shared

def save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf','svg']:fig.savefig(path.with_suffix('.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig)

# ------------------------------------------------------------------- ONN

def feature_plots(run):
    settings=json.loads((run/'settings.json').read_text());meta=json.loads((run/'provenance.json').read_text())
    out=run/'plots';count=settings['n_layers']
    with np.load(run/'features_before_after.npz') as data:
        labels=data['labels'];assert len(labels)==10000
        colors=plt.get_cmap('tab10').colors
        for projection in ['pca','circular']:
            fig,axes=plt.subplots(2,count,figsize=(6*count,11.5),squeeze=False)
            for j in range(count):
                before=data[f'before_{j}'].astype(float);after=data[f'after_{j}'].astype(float);refs=data[f'refs_{j}'].astype(float)
                assert before.shape==after.shape==(10000,settings['n_ports'])
                if projection=='circular':
                    center=refs.mean(0);angles=np.arange(len(refs))*2*np.pi/len(refs)
                    circle=np.column_stack((np.cos(angles),np.sin(angles)))
                    basis=np.linalg.pinv(refs-center)@circle
                    assert np.allclose((refs-center)@basis,circle,atol=1e-5)
                else:
                    combined=np.concatenate((before,after));center=combined.mean(0);centered=combined-center
                    _,vectors=np.linalg.eigh(centered.T@centered);basis=vectors[:,-2:][:,::-1]
                bp=(before-center)@basis;ap=(after-center)@basis;rp=(refs-center)@basis
                xy=np.concatenate((bp,ap,rp));lo=xy.min(0);hi=xy.max(0);mid=(lo+hi)/2;extent=(hi-lo).max()*1.12
                if projection=='circular':mid=np.zeros(2);extent=2*max(1,np.abs(xy).max())*1.12
                for row,(points,accuracy) in enumerate([(bp,meta['before_accuracy'][j]),(ap,meta['after_accuracy'][j])]):
                    ax=axes[row,j]
                    original=before if row==0 else after
                    center_offset=float(np.linalg.norm(original.mean(axis=0)-refs.mean(axis=0)))
                    data_center=points.mean(axis=0)
                    reference_center=rp.mean(axis=0)
                    for c,color in enumerate(colors):
                        sample=points[labels==c]
                        ax.scatter(*sample.T,s=5,color=color,alpha=.25,linewidths=0,rasterized=True)
                        ax.scatter(*sample.mean(0),s=80,facecolors='none',edgecolors=color,lw=1.5,zorder=5)
                        ax.scatter(*rp[c],s=140,marker='*',color=color,edgecolors='black',lw=.6,zorder=6)
                        ax.annotate(str(c),rp[c],xytext=(4,4),textcoords='offset points',fontsize=11)
                    ax.scatter(*data_center,marker='+',s=150,color='black',linewidths=2,zorder=8)
                    ax.scatter(*reference_center,marker='x',s=75,color='black',linewidths=1.8,zorder=8)
                    if projection=='circular':
                        angle=np.linspace(0,2*np.pi,240);ax.plot(np.cos(angle),np.sin(angle),ls='--',color='gray',alpha=.4)
                    ax.set_xlim(mid[0]-extent/2,mid[0]+extent/2);ax.set_ylim(mid[1]-extent/2,mid[1]+extent/2);ax.set_aspect('equal',adjustable='box')
                    state='Before' if row==0 else 'After'
                    ax.set_title(f'{state}: layer {j+1}\nPrototype readout accuracy {accuracy:.2f}%\nOriginal-space centre offset: {center_offset:.3f}',weight='bold',pad=10)
                    prefix='Canonical coordinate' if projection=='circular' else 'Principal component'
                    ax.set_xlabel(prefix+' 1');ax.set_ylabel(prefix+' 2');ax.grid(ls=':',alpha=.25);ax.set_axisbelow(True)
            method=STYLES[settings['solver']][0]
            if settings.get('feature_readout')=='centered':method+=' | centred electronic readout'
            fig.suptitle(f'{method} | {settings["input_size"]} × {settings["input_size"]} MNIST | all 10,000 test samples',fontsize=18,y=.985)
            note='Actual saved before/after checkpoints; identical projection and limits within each layer.'
            if projection=='circular':note+=' Circular prototype geometry is imposed by the projection.'
            if settings['solver'].startswith('bp'):note+=' BP prototypes are diagnostic only, not the trained readout.'
            fig.text(.5,.015,note,ha='center',fontsize=11)
            handles=[Line2D([],[],ls='',marker=m,color='gray',markerfacecolor='none' if label=='Class means' else 'gray',markersize=size,label=label)
                     for m,size,label in [('o',5,'All test samples'),('o',8,'Class means'),('*',11,'Fixed prototypes')]]
            handles.extend([Line2D([],[],ls='',marker='+',color='black',markersize=11,label='Global data centre'),
                            Line2D([],[],ls='',marker='x',color='black',markersize=9,label='Simplex centre')])
            fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.045),ncol=3,frameon=True)
            fig.tight_layout(rect=(0,.11,1,.94),h_pad=3,w_pad=3)
            save(fig,out/f'features_before_after_{projection}')


def learning_curves(base):
    rows=[]
    for method in STYLES:
        path=base/method/'history.csv'
        if path.exists():
            with path.open() as f:rows.extend(csv.DictReader(f))
    if not rows:return
    out=base/'plots';out.mkdir(exist_ok=True)
    fields=list(rows[0]);
    with (base/'all_methods_history.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    fig,axes=plt.subplots(1,2,figsize=(15,6.8))
    for method,(label,color,ls) in STYLES.items():
        records=[r for r in rows if r['method']==method]
        if not records:continue
        for ax,key in zip(axes,['test_accuracy_percent','online_train_accuracy_percent']):
            available=[r for r in records if r.get(key)]
            ax.plot([int(r['global_epoch']) for r in available],[float(r[key]) for r in available],label=label,color=color,ls=ls,lw=2)
    for ax,title,ylabel in zip(axes,['Measured full-test accuracy','Online training accuracy (active FF layer)'],['MNIST test accuracy (%)','Training accuracy (%)']):
        ax.set_title(title,weight='bold');ax.set_ylabel(ylabel)
        ax.set_xlabel('Completed training epochs');ax.set_ylim(0,100);ax.grid(ls=':',alpha=.3)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.02),ncol=4,frameon=True)
    fig.text(.5,.105,'BP: end-to-end epochs. FF: sequential layer epochs concatenated; each layer receives the requested epoch count.',ha='center',fontsize=11)
    fig.tight_layout(rect=(0,.15,1,1));save(fig,out/'all_methods_learning_curves')
    # Separate per-layer FF test readouts, preserving the sequential schedule.
    ff=[m for m in ['ff_ad','ff_dd'] if any(r['method']==m for r in rows)]
    if ff:
        fig,axes=plt.subplots(1,len(ff),figsize=(7*len(ff),5),squeeze=False,layout='constrained')
        for ax,method in zip(axes.flat,ff):
            records=[r for r in rows if r['method']==method]
            keys=[k for k in records[0] if k.startswith('test_layer_')]
            for key in keys:
                rr=[r for r in records if r.get(key)]
                ax.plot([int(r['global_epoch']) for r in rr],[float(r[key]) for r in rr],label=key.replace('test_','').replace('_accuracy_percent','').replace('_',' '),lw=2)
            ax.set_title(STYLES[method][0]);ax.set_xlabel('Completed sequential training epochs');ax.set_ylabel('Full-test layer accuracy (%)');ax.set_ylim(0,100);ax.legend();ax.grid(ls=':',alpha=.3)
        save(fig,out/'ff_layerwise_test_curves')

def onn_benchmark_main(argv=None):
    """Measured ONN learning curves and before/after features."""
    plt.rcParams.update(PAPER_RC)
    p = argparse.ArgumentParser(description=onn_benchmark_main.__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--curves-only', action='store_true')
    args = p.parse_args(argv)
    if args.run_dir:
        feature_plots(args.run_dir)
    elif not args.curves_only:
        for method in STYLES:
            run = args.output / method
            if (run / 'complete.json').exists():
                feature_plots(run)
    learning_curves(args.output)


# --------------------------------------- classification

CLASSIFICATION_STYLES = [('BP+AD', '#E69F00', 'o', '-'), ('BP+DD', '#D55E00', '^', ':'),
          ('FF+AD', '#0072B2', 'x', '-'), ('FF+DD (FFzero)', '#009E73', 'D', ':')]

def _classification_parameter_count(dataset, model, width, depth):
    if model == 'mlp':
        return 784*width + width + (depth-1)*(width*width+width) + width*10+10
    conv = width*36+width + width*width*36+width
    return conv + (width*36*10+10 if dataset == 'MNIST' else width*36*100+100+100*10+10)

def classification_main(argv=None):
    """Plot MLP or CNN classification results."""
    # Deferred: benchmarks.sweep_classification imports this module.
    from benchmarks.sweep_classification import (CNN_CHANNELS, DATASETS, METHODS, keys_for,
                                                 read_records)
    p = argparse.ArgumentParser(description=classification_main.__doc__)
    p.add_argument('runs', type=Path)
    p.add_argument('--model', choices=('mlp', 'cnn'), required=True)
    p.add_argument('--widths', nargs='+', type=int, choices=(10, 50, 100))
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--seeds', nargs='+', type=int, choices=range(5), default=list(range(5)))
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--train-size', type=int, choices=(60000,), default=60000)
    p.add_argument('--fashion-max-channels', type=int,
                   help='CNN only: largest FashionMNIST channel count to display')
    p.add_argument('--output', type=Path)
    p.add_argument('--dpi', type=int, default=300)
    p.add_argument('--preview-available', action='store_true',
                   help='Plot available historical results, explicitly labeled incomplete/unverified')
    p.add_argument('--compact-panels', action='store_true',
                   help='CNN only: compact side-by-side (a,b) layout')
    args = p.parse_args(argv)
    if args.widths and args.model != 'mlp':
        p.error('--widths requires --model mlp')
    args.widths = args.widths or [50]
    if args.fashion_max_channels is not None and args.model != 'cnn':
        p.error('--fashion-max-channels requires --model cnn')
    if args.compact_panels and (args.model != 'cnn' or set(args.datasets) != set(DATASETS)):
        p.error('--compact-panels requires --model cnn with both datasets')
    typography = {
        'font.size': 16,
        'axes.titlesize': 20,
        'axes.labelsize': 18,
        'xtick.labelsize': 16,
        'ytick.labelsize': 16,
        'legend.fontsize': 14,
        'figure.titlesize': 18,
    }
    if args.compact_panels:
        typography.update({'font.size': 9, 'axes.titlesize': 11,
                           'axes.labelsize': 10, 'xtick.labelsize': 9,
                           'ytick.labelsize': 9, 'legend.fontsize': 7})
    plt.rcParams.update(typography)
    args.seeds = sorted(set(args.seeds))
    records = read_records([args.runs], args.model, args.epochs, args.train_size)
    expected = tuple(k for k in keys_for(args.model) if k[0] in args.datasets and k[-1] in args.seeds
                     and (args.model != 'mlp' or k[3] in args.widths)
                     and (args.model != 'cnn' or k[0] != 'FashionMNIST'
                          or args.fashion_max_channels is None or k[3] <= args.fashion_max_channels))
    records = {k: r for k, r in records.items() if k in expected}
    if args.preview_available:
        # A historical preview never fills absent settings or invents seeds.
        records = {}
        from results_store import read_rows
        for row in read_rows(args.runs):
            try:
                key = tuple(row[k] for k in ('dataset', 'model', 'solver', 'width', 'depth', 'seed'))
                value = float(row['test_accuracy_percent'])
                if (key in expected and row.get('epochs') == args.epochs
                        and row.get('train_size') == args.train_size
                        and row.get('test_size') == 10000
                        and row.get('status', 'complete') == 'complete'
                        and row.get('completed_epochs', args.epochs) == args.epochs
                        and math.isfinite(value) and 0 <= value <= 100):
                    records[key] = row
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
        if not records:
            raise SystemExit(f'No available {args.model.upper()} records match the requested dataset sizes and epochs.')
    elif set(records) != set(expected):
        raise SystemExit(f'{args.model.upper()} incomplete: {len(records)}/{len(expected)} compatible runs. Plot withheld.')
    if args.model == 'mlp':
        panels = [(d, 'mlp', w, list(range(1, 9))) for d in DATASETS if d in args.datasets for w in (10, 50, 100) if w in args.widths]
        if args.preview_available:
            panels = [(d, m, w, sorted({k[4] for k in records if k[0] == d and k[3] == w}))
                      for d, m, w, _ in panels if any(k[0] == d and k[3] == w for k in records)]
        cols = min(3, len(panels))
        rows = (len(panels) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(7, 8) if len(panels) == 1 else (14, 8*rows), constrained_layout=True)
        for unused in np.asarray(axes).reshape(-1)[len(panels):]:
            unused.set_visible(False)
    else:
        fig, axes = plt.subplots(1, len(set(args.datasets)),
                                 figsize=((8.0, 4.1) if args.compact_panels else
                                          (5, 5.7) if len(set(args.datasets)) == 1 else (11.5, 5.7)),
                                 constrained_layout=True)
        panels = [('MNIST', 'cnn', None, list(CNN_CHANNELS['MNIST'])),
                  ('FashionMNIST', 'cnn', None,
                   [x for x in CNN_CHANNELS['FashionMNIST']
                    if args.fashion_max_channels is None or x <= args.fashion_max_channels])]
        panels = [panel for panel in panels if panel[0] in args.datasets]
        if any(not panel[3] for panel in panels):
            p.error('--fashion-max-channels must be at least 8')
    for panel_index, (ax, (dataset, model, width, xs)) in enumerate(zip(np.asarray(axes).flat, panels)):
        if args.model == 'mlp' or (args.model == 'cnn' and args.preview_available and not args.compact_panels):
            ax.set_box_aspect(1 / 1.3)
        step = xs[1]-xs[0] if len(xs) > 1 else 1
        counts = []
        for i, (method, (label, color, marker, line)) in enumerate(zip(METHODS, CLASSIFICATION_STYLES)):
            groups = [[records[(dataset, model, method, width if model == 'mlp' else x,
                                x if model == 'mlp' else 2, seed)]['test_accuracy_percent']
                       for seed in args.seeds if (dataset, model, method, width if model == 'mlp' else x,
                                               x if model == 'mlp' else 2, seed) in records] for x in xs]
            counts.extend(len(g) for g in groups)
            ax.plot(xs, [np.median(g) if g else np.nan for g in groups], color=color,
                    marker=marker, linestyle=line, linewidth=1.35, markersize=4.2, zorder=4)
            # A single observation has no measurable interquartile spread.
            box_groups = [(x, g) for x, g in zip(xs, groups) if len(g) > 1]
            if box_groups:
                ax.boxplot([g for x, g in box_groups], positions=[x for x, g in box_groups],
                           widths=step*(0.56-0.12*i), manage_ticks=False,
                           patch_artist=True, showfliers=args.model == 'mlp',
                           flierprops=dict(marker='o', markersize=3, markerfacecolor='none',
                                           markeredgecolor=color, markeredgewidth=0.75),
                           boxprops=dict(facecolor=color, edgecolor=color, alpha=0.32),
                           medianprops=dict(color='black', linewidth=1.1),
                           whiskerprops=dict(color=color), capprops=dict(color=color))
            if args.model == 'cnn' and not args.compact_panels:
                for x, values in zip(xs, groups):
                    ax.scatter([x] * len(values), values, s=12, color=color, marker=marker)
        ax.set_title((f'({"ab"[panel_index]}) {dataset}'
                      if args.compact_panels else
                      dataset + (f' — MLP width={width}' if width else '')),
                     loc='left' if args.compact_panels else 'center', fontweight='bold')
        if args.preview_available:
            seed_text = str(counts[0]) if min(counts) == max(counts) else f'{min(counts)}–{max(counts)}'
            title = f'{dataset} — MLP width={width}' if args.model == 'mlp' else dataset
            if args.model == 'mlp':
                ax.set_title(f'{title}\n{seed_text} seed(s)/configuration; {sum(counts)}/{4 * len(xs) * len(args.seeds)} runs', fontweight='bold')
            elif not args.compact_panels:
                ax.set_title(f'{title} — CNN', fontweight='bold')
        ax.set_xlabel('MLP depth' if width else 'CNN channels per layer')
        ax.set_ylabel('Test accuracy (%)')
        ax.set_xticks(xs)
        ax.grid(alpha=0.4, linestyle=':')
        top = ax.secondary_xaxis('top')
        ticks = xs[1::2]
        top.set_xticks(ticks)
        top.set_xticklabels([f'{_classification_parameter_count(dataset, model, width or x, x if width else 2):,}' for x in ticks],
                            fontsize=8 if args.compact_panels else 14)
        top.set_xlabel('Total parameters', fontsize=9 if args.compact_panels else 16)
        legend_options = (dict(loc='lower left' if dataset == 'MNIST' else 'center right', fontsize=7)
                          if args.compact_panels else
                          dict(loc='center left', bbox_to_anchor=(0.02, 0.48), fontsize=12)
                          if args.model == 'cnn' and args.preview_available else dict(fontsize=14))
        ax.legend(handles=[Line2D([0], [0], label=l, color=c, marker=m, linestyle=s)
                           for l,c,m,s in CLASSIFICATION_STYLES], **legend_options)
    if not args.compact_panels:
        if args.preview_available and args.model == 'cnn':
            if len(panels) > 1:
                fig.suptitle('CNN classification')
        else:
            fig.suptitle((f'{args.model.upper()}: historical preview\nSettings not fully verified; '
                          if args.preview_available else f'{args.model.upper()}: classification — {len(args.seeds)} seed(s)/configuration'
                          + ('\n' if args.model == 'mlp' else ', '))
                         + f'{args.epochs} epochs, {args.train_size:,} training images')
    if args.compact_panels:
        fig.set_layout_engine(None)
        fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=2.0)
    elif args.preview_available and args.model == 'cnn':
        fig.set_layout_engine(None)
        fig.tight_layout(rect=(0, 0.08, 1, 0.94 if len(panels) > 1 else 0.99))
        fig.text(0.5, 0.015,
                 'Five seeds per setting. Historical DD results precede the BatchNorm probe fix.',
                 ha='center', fontsize=9)
    output = args.output or args.runs.with_name(f'{args.model}{"_preview" if args.preview_available else ""}.png')
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.model == 'mlp':
        # Resolve the secondary-axis title before the final layout pass.
        fig.canvas.draw()
    fig.savefig(output, dpi=args.dpi, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {output.resolve()}')

# -------------------------------------------------- regression

REGRESSION_STYLES = {
    "bp_ad": ("BP+AD", "#E69F00", "o", "-"),
    "bp_dd": ("BP+DD", "#D55E00", "^", ":"),
    "ff_ad": ("FF+AD", "#0072B2", "x", "-"),
    "ff_dd": ("FF+DD (FFzero)", "#009E73", "D", ":"),
}

REGRESSION_METHODS = tuple(REGRESSION_STYLES)

def _regression_parameter_count(dataset: str, model: str, width: int, paradigm: str) -> int:
    """Count optimized weights/biases; fixed mappings and frozen BN are excluded."""
    if paradigm not in ("bp", "ff"):
        raise ValueError(f"Unknown training paradigm: {paradigm}")
    output_dimension = 1 if paradigm == "bp" else 10
    if model == "cnn":
        conv1 = width * 6 * 6 + width
        conv2 = width * width * 6 * 6 + width
        classifier = (width * 6 * 6 + 1) * output_dimension
        return conv1 + conv2 + classifier
    input_dimension = {"function1": 2, "function2": 5, "MNIST": 784}[dataset]
    return (
        input_dimension * width + width
        + width * width + width
        + (width + 1) * output_dimension
    )

def regression_main(argv=None):
    """Plot selected regression tasks."""
    from sweep_regression import TASKS, add_task_arguments, selected_keys, read_records
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument('--initialization', choices=('original', 'gaussian'), default='original')
    parser.add_argument('--init-std', type=float, default=0.01)
    parser.add_argument("--solvers", nargs='+', choices=REGRESSION_METHODS, default=list(REGRESSION_METHODS))
    parser.add_argument("--mnist-train-size", type=int, choices=(60000,), default=60000)
    add_task_arguments(parser)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--plot-style", choices=("bands", "boxplot"), default="bands")
    parser.add_argument("--clip-negative-r2", action="store_true",
                        help="Display negative R2 values as zero and annotate the figure")
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    parser.add_argument("--allow-legacy-mnist", action="store_true",
                        help="Diagnostic only: show historical MNIST runs, labeled as requiring rerun")
    args = parser.parse_args(argv)
    plt.rcParams.update({
        "font.size": 14, "axes.titlesize": 16, "axes.labelsize": 16,
        "xtick.labelsize": 13, "ytick.labelsize": 14,
        "legend.fontsize": 13, "figure.titlesize": 18,
    })

    methods = tuple(m for m in REGRESSION_METHODS if m in args.solvers)
    expected_keys = set(selected_keys(args.tasks, args.seeds, methods))
    unique = read_records([args.runs.resolve()], args.epochs, args.mnist_train_size,
                          allow_legacy_mnist=args.allow_legacy_mnist,
                          learning_rate=args.learning_rate, reuse_tasks=args.reuse_tasks, initialization=args.initialization, init_std=args.init_std)
    unique = {k: r for k, r in unique.items() if k in expected_keys}
    if set(unique) != expected_keys:
        raise SystemExit(f"Regression sweep incomplete: {len(unique)}/{len(expected_keys)} compatible runs. Plot withheld.")

    grouped: dict[tuple[str, str, str, int], list[float]] = defaultdict(list)
    for (dataset, model, solver, width, _seed), row in unique.items():
        value = float(row["test_r2"])
        grouped[(dataset, model, solver, width)].append(max(0., value) if args.clip_negative_r2 else value)

    panels = [spec for name, spec in TASKS.items() if name in args.tasks]
    figure, axes = plt.subplots(
        1, len(panels), figsize=(7, 9.5) if len(panels) == 1 else (6.5 * len(panels), 9.5),
        sharey=False, constrained_layout=True
    )
    axes = np.atleast_1d(axes)
    for axis, (dataset, model, widths) in zip(axes, panels):
        label = dataset.replace("function", "synthetic function ")
        title = f"{model.upper()} for {label}"
        xlabel = "MLP width" if model == "mlp" else "CNN channels per layer"
        axis.set_box_aspect(1)
        step = float(widths[1] - widths[0])
        counts = []
        for method_index, method in enumerate(methods):
            available = [
                (width, grouped[(dataset, model, method, width)])
                for width in widths
                if grouped.get((dataset, model, method, width))
            ]
            if not available:
                continue
            positions = np.asarray([item[0] for item in available], dtype=float)
            point_groups = [item[1] for item in available]
            counts.extend(len(values) for values in point_groups)
            label, color, marker, linestyle = REGRESSION_STYLES[method]
            medians = [float(np.median(values)) for values in point_groups]
            axis.plot(
                positions,
                medians,
                color=color,
                linestyle=linestyle,
                marker=marker,
                markersize=4.2,
                linewidth=1.35,
                zorder=4,
            )
            if len(set(args.seeds)) > 1 and args.plot_style == "boxplot":
                axis.boxplot(
                    point_groups, positions=positions, widths=step * (0.56 - 0.12 * method_index),
                    manage_ticks=False, patch_artist=True,
                    boxprops=dict(facecolor=color, edgecolor=color, alpha=0.32),
                    medianprops=dict(color="black", linewidth=1.1),
                    whiskerprops=dict(color=color), capprops=dict(color=color),
                    flierprops=dict(marker="o", markersize=3, markerfacecolor="none", markeredgecolor=color),
                )
            elif len(set(args.seeds)) > 1:
                lower, upper = np.percentile(point_groups, [25, 75], axis=1)
                axis.fill_between(positions, lower, upper, color=color, alpha=0.12,
                                  linewidth=0, zorder=1)
                # All five observations at their true x coordinate: no jitter/shift.
                for x, values in zip(positions, point_groups):
                    axis.scatter([x] * len(values), values, s=8, color=color,
                                 alpha=0.35, linewidths=0, zorder=2)


        count_text = (
            f"1 seed/configuration (seed {args.seeds[0]})"
            if counts and min(counts) == max(counts) == 1
            else f"{counts[0]} seeds/configuration"
            if counts and min(counts) == max(counts)
            else f"{min(counts)}-{max(counts)} seeds/configuration"
            if counts
            else "no results"
        )
        completed = sum(counts)
        expected = len(methods) * len(widths) * len(set(args.seeds))
        coverage = f"{completed}/{expected} runs"
        if completed < expected:
            coverage += " (incomplete)"
        axis.set_title(title, fontweight="bold", fontsize=16)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(r"Test $R^2$")
        if args.clip_negative_r2:
            axis.set_ylim(bottom=0)
        panel_values = [
            value
            for method in methods
            for width in widths
            for value in grouped.get((dataset, model, method, width), [])
        ]
        if panel_values and min(panel_values) < -10:
            axis.set_yscale("symlog", linthresh=1)
            axis.set_ylabel(r"Test $R^2$ (symmetric log scale)")
        axis.set_xticks(widths)
        axis.set_xticklabels(widths, fontsize=13)
        axis.grid(True, linestyle=":", linewidth=0.7, alpha=0.55)

        label_widths = widths[1::2]
        for paradigm, height, color in (("bp", 1.0, "#B36B00"), ("ff", 1.10, "#0072B2")):
            top = axis.secondary_xaxis(height)
            top.set_xticks(label_widths)
            top.set_xticklabels(
                [f"{_regression_parameter_count(dataset, model, width, paradigm):,}" for width in label_widths],
                fontsize=11,
            )
            top.set_xlabel(f"{paradigm.upper()} parameters", fontsize=14, color=color, labelpad=2)
            top.tick_params(axis="x", colors=color, pad=2)
            top.spines["top"].set_color(color)

    if not axes[0].get_ylabel():
        axes[0].set_ylabel(r"Test $R^2$")
    handles = [
        Line2D(
            [0], [0], color=color, marker=marker, linestyle=linestyle,
            linewidth=1.35, markersize=5, label=label,
        )
        for label, color, marker, linestyle in (REGRESSION_STYLES[m] for m in methods)
    ]
    for axis in axes:
        axis.legend(handles=handles, loc="best", fontsize=13)
    note = "Lines: median; shading: interquartile range; dots: individual seeds."
    if args.plot_style == "boxplot":
        note = "Lines: median; boxes: interquartile range; whiskers: 1.5 × IQR; hollow circles: outliers."
    if args.clip_negative_r2:
        note += "\nNegative R² values displayed as 0; raw results unchanged."
    if args.reuse_tasks:
        note += " Reused saved tasks: " + ", ".join(args.reuse_tasks) + "."

    if args.clip_negative_r2:
        figure.suptitle("Negative test R² values are shown as zero", fontsize=12)
    output = args.output or args.runs.resolve().with_name("regression.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.canvas.draw()
    figure.savefig(output, dpi=args.dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved regression plot: {output.resolve()}")

def _no_options(argv, name, summary=''):
    """These figures never took an option; say so rather than ignore one."""
    if not argv:
        return
    if set(argv) & {'-h', '--help'}:
        raise SystemExit(f'usage: python core/plotting.py {name}\n\n'
                         f'{summary}\nThis figure takes no options.')
    raise SystemExit(f'{name} takes no options, got: {" ".join(argv)}')


# ------------------------------------------------ SI: layerwise features


def si_mlp_features(cache, tag, method_title, seed=0):
    output = BASE/'si_mlp_features'; output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':14,'axes.titlesize':16,'axes.labelsize':16,
                         'xtick.labelsize':13,'ytick.labelsize':13,'legend.fontsize':13})
    # Digit colors matched to the photonic feature figure, in class order 0–9.
    colors = matplotlib.colors.ListedColormap([
        '#00CFFF', '#FF00FF', '#4040FF', '#FFD43B', '#228B22',
        '#FF3030', '#FF8060', '#C99528', '#FF69B4', '#C080FF',
    ])
    for circular in (False, True):
        fig,axes = plt.subplots(2,3,figsize=(16,12))
        metric_rows=[]
        circular_extent=1.0
        with np.load(cache,allow_pickle=False) as data:
            labels=data['labels_0']
            for i,ax in enumerate(axes.flat):
                features=data[f'features_0_{i}'];refs=data[f'refs_0_{i}']
                if circular:
                    center=refs.mean(0)
                    angles=np.arange(10)*2*np.pi/10
                    circle=np.column_stack((np.cos(angles),np.sin(angles)))
                    basis=np.linalg.pinv(refs-center)@circle
                    if not np.allclose((refs-center)@basis,circle,atol=1e-5):
                        raise ValueError('Cannot map references to the canonical circle')
                else:
                    center=features.mean(0)
                    _,singular,vt=np.linalg.svd(features-center,full_matrices=False)
                    basis=vt[:2].T
                projected=(features-center)@basis;rp=(refs-center)@basis
                data_center=(features.mean(0)-center)@basis
                ref_center=(refs.mean(0)-center)@basis
                means=np.stack([features[labels==c].mean(0) for c in range(10)])
                mp=(means-center)@basis
                for c in range(10):
                    pts=projected[labels==c]
                    ax.scatter(*pts.T,s=5,color=colors(c),alpha=.18,linewidths=0)
                    ax.scatter(*mp[c],s=100,facecolors='none',edgecolors=[colors(c)],linewidths=2,zorder=5)
                    ax.scatter(*rp[c],s=180,marker='*',color=colors(c),edgecolors='black',linewidths=.7,zorder=6)
                    ax.annotate(str(c),rp[c],xytext=(5,5),textcoords='offset points',fontsize=11,
                                bbox=dict(facecolor='white',alpha=.7,edgecolor='none',pad=.4),zorder=7)
                ax.scatter(*data_center,marker='+',s=200,color='black',linewidths=2.4,zorder=8)
                ax.scatter(*ref_center,marker='x',s=120,color='black',linewidths=2.2,zorder=8)
                name=f'Hidden layer {i+1}' if i<5 else 'Output layer'
                full=float(data['layer_accuracy_0'][i])
                ax.set_title(f'{name}\nTest accuracy: {full:.2f}%',fontweight='bold')
                if circular:
                    ax.set_xlabel('Canonical coordinate 1');ax.set_ylabel('Canonical coordinate 2')
                    theta=np.linspace(0,2*np.pi,200)
                    ax.plot(np.cos(theta),np.sin(theta),color='gray',linestyle='--',alpha=.3,zorder=0)
                else:
                    var=singular**2/(singular**2).sum()*100
                    ax.set_xlabel('Principal component 1');ax.set_ylabel('Principal component 2')
                ax.set_box_aspect(1.0);ax.grid(linestyle=':',alpha=.25);ax.set_axisbelow(True)
                # Same numeric scale in x/y avoids distortion of the PCA geometry.
                xy=np.concatenate([projected,rp,mp,data_center[None],ref_center[None]]);lo=xy.min(0);hi=xy.max(0);mid=(hi+lo)/2
                circular_extent=max(circular_extent,float(np.abs(xy[:,0]).max()),float(np.abs(xy[:,1]).max()))
                height=max(hi[1]-lo[1],hi[0]-lo[0])*1.18
                ax.set_xlim(mid[0]-height/2,mid[0]+height/2)
                ax.set_ylim(mid[1]-height/2,mid[1]+height/2)
                pred=(features@refs.T).argmax(1)
                for c in range(10):
                    metric_rows.append(dict(layer=i+1,class_id=c,shown_samples=int((labels==c).sum()),
                                            shown_class_accuracy=100*float((pred[labels==c]==c).mean()),
                                            full_test_layer_accuracy=full))
        if circular:
            radius=circular_extent*1.12
            for ax in axes.flat:
                ax.set_xlim(-radius,radius);ax.set_ylim(-radius,radius)
        handles=[Line2D([],[],marker='o',linestyle='',color='gray',markersize=5,label='Test samples'),
                 Line2D([],[],marker='o',linestyle='',markerfacecolor='none',color='black',markersize=9,label='Class means'),
                 Line2D([],[],marker='*',linestyle='',color='gray',markeredgecolor='black',markersize=12,label='Prototype vectors'),
                 Line2D([],[],marker='+',linestyle='',color='black',markeredgewidth=2,markersize=12,label='Global data center'),
                 Line2D([],[],marker='x',linestyle='',color='black',markeredgewidth=2,markersize=10,label='Reference center')]
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.035),ncol=3,frameon=True,fontsize=15)
        fig.suptitle(f'Layerwise MLP features on MNIST · {method_title}',fontsize=20,y=.99)
        fig.text(.5,.95,f'Independent prototypes · seed {seed} · 100 epochs/layer · all 10,000 test samples',ha='center',fontsize=14)
        note=('Canonical circular coordinates · reference-defined linear maps; circular reference geometry is imposed, not learned' if circular else
              'L2-normalized local features · separate PCA per layer; features and references share the same transform within each panel')
        fig.text(.5,.012,note,ha='center',fontsize=11)
        fig.tight_layout(rect=(0,.13,1,.93),h_pad=3.5);path=output/f'mlp_mnist_{tag}_layerwise_{"circular" if circular else "pca"}_seed{seed}.png'
        fig.savefig(path,dpi=300);plt.close(fig);print(path)
        with (output/f'mlp_mnist_{tag}_feature_metrics_seed{seed}.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(metric_rows[0]));writer.writeheader();writer.writerows(metric_rows)


def si_cnn_features(cache, tag, method_title, seed=0):
    out=BASE/'si_cnn_features';out.mkdir(parents=True,exist_ok=True)
    colors=['#00CFFF','#FF00FF','#4040FF','#FFD43B','#228B22','#FF3030','#FF8060','#C99528','#FF69B4','#C080FF']
    plt.rcParams.update({'font.size':14,'axes.titlesize':16,'axes.labelsize':16,'xtick.labelsize':13,'ytick.labelsize':13})
    with np.load(cache,allow_pickle=False) as arrays:
        labels=arrays['labels'];panels=[]
        for i in range(3):
            x=arrays[f'features_{i}'];r=arrays[f'refs_{i}']
            if i<2:
                for channel in range(3):
                    panels.append((i,channel,x[:,channel].astype(float),r[channel].astype(float)))
            else:panels.append((i,None,x.astype(float),r.astype(float)))
    metrics=[]
    for circular in (False,True):
        fig,grid=plt.subplots(3,3,figsize=(17,19));extent=1.
        axes=list(grid[0])+list(grid[1])+[grid[2,1]]
        grid[2,0].axis('off');grid[2,2].axis('off')
        for panel,(ax,(i,channel,x,r)) in enumerate(zip(axes,panels)):
            origin=r.mean(0) if circular else x.mean(0)
            if circular:
                angles=np.arange(10)*2*np.pi/10
                target=np.column_stack((np.cos(angles),np.sin(angles)))
                basis=np.linalg.pinv(r-origin,rcond=1e-7)@target
                assert np.allclose((r-origin)@basis,target,atol=1e-5)
            else:
                _,_,vt=np.linalg.svd(x-origin,full_matrices=False);basis=vt[:2].T
            points=(x-origin)@basis;refs=(r-origin)@basis
            means=np.stack([x[labels==c].mean(0) for c in range(10)])
            means=(means-origin)@basis
            dc=(x.mean(0)-origin)@basis;rc=(r.mean(0)-origin)@basis
            for c in range(10):
                ax.scatter(*points[labels==c].T,s=5,color=colors[c],alpha=.18,linewidths=0)
                ax.scatter(*means[c],s=100,facecolors='none',edgecolors=colors[c],linewidths=2,zorder=5)
                ax.scatter(*refs[c],s=180,marker='*',color=colors[c],edgecolors='black',linewidths=.7,zorder=6)
                ax.annotate(str(c),refs[c],xytext=(5,5),textcoords='offset points',fontsize=11,
                            bbox=dict(facecolor='white',alpha=.7,edgecolor='none',pad=.4),zorder=7)
            ax.scatter(*dc,marker='+',s=200,color='black',linewidths=2.4,zorder=8)
            ax.scatter(*rc,marker='x',s=120,color='black',linewidths=2.2,zorder=8)
            acc=100*((x@r.T).argmax(1)==labels).mean()
            name=f'Convolutional layer {i+1}, channel {channel+1}' if channel is not None else 'Output layer'
            ax.set_title(f'{name}\nTest accuracy: {acc:.2f}%',fontweight='bold',fontsize=14)
            prefix='Canonical coordinate' if circular else 'Principal component'
            ax.set_xlabel(prefix+' 1');ax.set_ylabel(prefix+' 2')
            ax.set_box_aspect(1);ax.grid(linestyle=':',alpha=.25);ax.set_axisbelow(True)
            xy=np.concatenate([points,refs,means,dc[None],rc[None]])
            mid=(xy.min(0)+xy.max(0))/2;size=np.ptp(xy,axis=0).max()*1.18
            ax.set_xlim(mid[0]-size/2,mid[0]+size/2);ax.set_ylim(mid[1]-size/2,mid[1]+size/2)
            extent=max(extent,float(np.abs(xy).max()))
            if not circular:metrics.append(dict(layer=i+1,channel=channel+1 if channel is not None else '',samples=len(labels),accuracy=acc,source=str(cache)))
        if circular:
            for ax in axes:
                ax.set_xlim(-extent*1.12,extent*1.12);ax.set_ylim(-extent*1.12,extent*1.12)
                t=np.linspace(0,2*np.pi,200);ax.plot(np.cos(t),np.sin(t),'--',color='gray',alpha=.3,zorder=0)
        handles=[Line2D([],[],marker='o',linestyle='',color='gray',markersize=5,label='Test samples'),
                 Line2D([],[],marker='o',linestyle='',markerfacecolor='none',color='black',markersize=9,label='Class means'),
                 Line2D([],[],marker='*',linestyle='',color='gray',markeredgecolor='black',markersize=12,label='Prototype vectors'),
                 Line2D([],[],marker='+',linestyle='',color='black',markeredgewidth=2,markersize=12,label='Global data center'),
                 Line2D([],[],marker='x',linestyle='',color='black',markeredgewidth=2,markersize=10,label='Reference center')]
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.025),ncol=3,frameon=True,fontsize=15)
        fig.suptitle(f'Layerwise CNN features on MNIST · {method_title}',fontsize=20,y=.995)
        fig.text(.5,.96,f'2 convolutional layers × 12 channels · fixed random Linear projection to 10 dimensions\nSeed {seed} · 100 epochs/layer · all 10,000 test samples · channels 1–3 selected in advance',ha='center',fontsize=13)
        note=('Canonical reference-defined maps; circular reference geometry is imposed, not learned.' if circular else
              'Separate PCA per panel; samples and references use the same transformation. Coordinates differ between panels.')
        fig.text(.5,.012,note,ha='center',fontsize=11)
        fig.tight_layout(rect=(0,.085,1,.94),h_pad=3,w_pad=2);path=out/f'cnn_mnist_{tag}_layerwise_{"circular" if circular else "pca"}_seed{seed}.png'
        fig.savefig(path,dpi=300);plt.close(fig);print(path)
    with (out/f'cnn_mnist_{tag}_feature_metrics_seed{seed}.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
# -------------------------------- SI: ResNet and Transformer comparisons


def _extension_comparison(architecture='transformer'):
    if architecture == 'resnet5':
        folder = run_dir(ROOT/'results/experiments/si_ff_extensions',
                         'extensions/sweep_resnet_transformer.py')
        source = folder/'runs.csv'
        title = 'ResNet for FashionMNIST'
        filename = 'accuracy_resnet.png'
    else:
        folder = run_dir(ROOT/'results/experiments/transformer_grouped_ffdd_frozen',
                         'extensions/sweep_transformer_grouped_dd.py')
        source = folder/'comparison.csv'
        title = 'Transformer for FashionMNIST'
        filename = 'accuracy_transformer.png'
    with source.open() as stream:
        rows = [r for r in csv.DictReader(stream)
                if r['architecture']==architecture and r['dataset']=='FashionMNIST']
    font_scale = .6 if architecture=='transformer' else 1.0
    plt.rcParams.update({'font.size':28*font_scale, 'axes.labelsize':32*font_scale,
                         'xtick.labelsize':28*font_scale, 'ytick.labelsize':26*font_scale})
    fig, ax = plt.subplots(figsize=(12.5,14))
    methods = [('bp_ad','BP+AD','#E69F00'), ('bp_dd','BP+DD','#D55E00'),
               ('ff_ad','FF+AD','#0072B2'), ('ff_dd','FF+DD (FFzero)','#009E73')]
    for position,(method,label,color) in enumerate(methods,1):
        group = [r for r in rows if r['solver']==method]
        if len(group)!=5 or {int(r['seed']) for r in group}!=set(range(5)):
            raise ValueError(f'Expected five distinct seeds for {method}')
        field = 'vote_accuracy' if method.startswith('ff') else 'output_accuracy'
        values = [float(r[field]) for r in group if r['status']=='complete']
        if not all(np.isfinite(values)):
            raise ValueError(f'Nonfinite completed result: {method}')
        if values:
            ax.boxplot([values],positions=[position],widths=.42,manage_ticks=False,
                       patch_artist=True,showfliers=False,
                       boxprops=dict(facecolor=color,edgecolor=color,alpha=.25),
                       medianprops=dict(color=color,linewidth=2),
                       whiskerprops=dict(color=color),capprops=dict(color=color))
            ax.scatter([position]*len(values),values,color=color,s=48,zorder=4)
            ax.text(position,max(values)+3,f'{np.median(values):.2f}%',ha='center',color=color)
        failures=sum(r['status']=='unstable' for r in group)
        if failures:
            ax.text(position,.25 if values else .08,f'{failures}/5 runs\nunstable',ha='center',color='crimson',
                    transform=ax.get_xaxis_transform())
    ax.set_xticks(range(1,5),[x[1] for x in methods])
    ax.set_xlim(.5,4.5); ax.set_ylim(0,100)
    ax.set_ylabel('Test accuracy (%)')
    ax.set_title(title.replace(' for ', ' for\n'),fontsize=38*font_scale,fontweight='bold',pad=22)
    ax.set_box_aspect(1/1.05)
    ax.grid(linestyle=':',alpha=.35); ax.set_axisbelow(True)
    fig.text(.5,.16,'5 seeds · DD: 10 directions\nLearning rate: 0.001',ha='center',fontsize=26*font_scale)
    schedule = '\nFF+DD: groupwise updates' if architecture=='transformer' else ''
    fig.text(.5,.035,'FF: voting readout; BP: output readout'+schedule+'\n'
             'Boxes: IQR; lines: medians; points: seeds.\nUnstable runs have no accuracy assigned.',
             ha='center',fontsize=22*font_scale,linespacing=1.35)
    fig.tight_layout(rect=(0,.23,1,1))
    path=folder/filename
    fig.savefig(path,dpi=300);plt.close(fig);print(path)

def si_transformer_main(argv=None):
    """Transformer extension comparison."""
    _no_options(argv, 'si-transformer', 'Transformer extension comparison.')
    _extension_comparison('transformer')


def si_resnet_main(argv=None):
    """ResNet5 extension comparison."""
    _no_options(argv, 'si-resnet', 'ResNet5 extension comparison.')
    _extension_comparison('resnet5')



# ------------------------------------------ SI: the two direction sweeps


def dd_directions_main(argv=None):
    """The two direction sweeps, in one figure."""
    # Deferred: the sweep is a sibling runner, not a core module.
    from mlp.sweep_mlp_dd_direction_count import TRAINING_CODE_SHA256, expected, recover
    parser=argparse.ArgumentParser(description='Plot the completed five-seed MNIST/FashionMNIST direction sweeps; no training.')
    parser.add_argument('--training-hash',default=TRAINING_CODE_SHA256,
                        help='Exact training-code hash recorded in the saved sweep')
    args=parser.parse_args(argv)
    base = ROOT/'results/experiments'
    seeds = list(range(5)); directions = list(range(1, 11))
    plt.rcParams.update({
        'font.family': 'Nimbus Sans', 'pdf.fonttype': 3, 'svg.fonttype': 'none',
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Nimbus Sans',
        'mathtext.it': 'Nimbus Sans:italic', 'mathtext.bf': 'Nimbus Sans:bold',
        'mathtext.cal': 'Nimbus Sans',
        'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 16,
        'xtick.labelsize': 13, 'ytick.labelsize': 14,
        'legend.fontsize': 13, 'figure.titlesize': 18,
    })
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.6), sharey=True)
    colors = {'ff': '#0072B2', 'bp': '#E69F00'}
    for ax, dataset, folder, letter in zip(axes, ['MNIST', 'FashionMNIST'],
                                         ['mnist_dd_directions', 'fmnist_dd_directions'], ['a', 'b']):
        source = base/folder/f'e100_{args.training_hash[:16]}'/'runs.csv'
        jobs = list(itertools.product(['ff_dd', 'bp_dd'], directions, seeds))
        jobs += list(itertools.product(['ff_ad', 'bp_ad'], [1], seeds))
        records = {k: recover(dict(expected(*k,100,dataset),training_code_sha256=args.training_hash),[source]) for k in jobs}
        missing = [k for k, v in records.items() if v is None]
        if missing:
            raise SystemExit(f'{dataset}: {len(missing)} missing compatible results; plot withheld.')
        for method, label in [('bp_ad','BP+AD'), ('ff_ad','FF+AD')]:
            values = [records[method,1,s]['test_accuracy_percent'] for s in seeds]
            color = colors[method[:2]]
            lo, hi = np.percentile(values,[25,75])
            ax.axhspan(lo, hi, color=color, alpha=.16)
            ax.axhline(np.median(values), color=color, linestyle='--', linewidth=1.7, label=label)
        for method, label, marker in [('bp_dd','BP+DD','o'), ('ff_dd','FF+DD (FFzero)','x')]:
            groups = [[records[method,p,s]['test_accuracy_percent'] for s in seeds] for p in directions]
            color = colors[method[:2]]
            ax.boxplot(groups, positions=directions, widths=.42, manage_ticks=False,
                       patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor=color,edgecolor=color,alpha=.25),
                       medianprops=dict(color=color),whiskerprops=dict(color=color),capprops=dict(color=color))
            for p, values in zip(directions,groups):
                ax.scatter([p]*5, values, color=color, alpha=.65, s=15, zorder=3)
            ax.plot(directions,np.median(groups,axis=1),color=color,marker=marker,
                    linewidth=1.8,markersize=5,label=label,zorder=4)
        ax.set_title(f'({letter}) MLP for {dataset}', fontweight='bold')
        ax.set_xlabel(r'Number of DD directions, $P$')
        ax.set_xticks(directions); ax.set_xlim(.5,10.5); ax.set_ylim(0,100)
        ax.set_box_aspect(1 / 1.3)
        ax.set_axisbelow(True)
        ax.grid(axis='both', linestyle=':', linewidth=.8, alpha=.35)
        for spine in ax.spines.values():
            spine.set_visible(True)
        handles, labels = ax.get_legend_handles_labels()
        order = [0, 2, 1, 3]
        ax.legend([handles[i] for i in order], [labels[i] for i in order],
                  loc='best', frameon=True, framealpha=.95, fontsize=15)
    axes[0].set_ylabel('Test accuracy (%)')
    fig.set_size_inches(13,5.5)
    fig.tight_layout(pad=1.0)
    output = base/'dd_directions_combined';output.mkdir(parents=True,exist_ok=True)
    path = output/'accuracy_vs_directions_MNIST_FashionMNIST_5seeds.png'
    fig.savefig(path,dpi=300)
    fig.savefig(path.with_suffix('.pdf'))
    fig.savefig(path.with_suffix('.svg'))
    plt.close(fig)
    print(path)


# ---------------------------------------------------- SI: FF+DD features


def _capture_dd_features(path,kind):
    # Deferred: this figure runs inference, the rest of the module does not.
    import torch
    from torch.nn import functional as F
    from core.solver import mlp_model, cnn_model
    from torchvision.datasets import MNIST
    from torchvision.transforms import ToTensor
    saved=torch.load(path,map_location='cpu',weights_only=True)
    assert saved['status']=='complete'
    opt=dict(saved['options'],device='cpu',logger=logging.getLogger('feature_inference'))
    opt['ref']={f'layer_{i}':r for i,r in enumerate(saved['references'])}
    model=(mlp_model if kind=='mlp' else cnn_model)(opt)
    if kind=='cnn':
        model.mapping_layer(torch.zeros(1,1,28,28))
        for layer,mappings in zip(model.layers,saved['mappings']):
            for mapping,state in zip(layer.mapping,mappings):mapping.load_state_dict(state)
    model.load_state_dict(saved['state_dict'],strict=True);model.eval()
    if kind == 'cnn':
        # The FF classifier scores each test batch with batch statistics.
        # Reproduce that readout without updating the checkpoint's running moments.
        for layer in model.layers[:model.num_cnn_layers]:
            layer.batch_norm.train()
            layer.batch_norm.track_running_stats = False
    dataset=MNIST(str(ROOT/'datasets'),train=False,download=False,transform=ToTensor())
    counts=np.zeros(10,int);features=[[] for _ in model.layers];labels=[]
    full_correct=np.zeros(len(model.layers),int);selected_correct=full_correct.copy()
    with torch.inference_mode():
        for start in range(0,len(dataset),opt['batch_size']):
            batch=[dataset[j] for j in range(start,min(start+opt['batch_size'],len(dataset)))]
            x=torch.stack([a for a,b in batch]);y=torch.tensor([b for a,b in batch])
            minimum=x.amin((1,2,3),keepdim=True);maximum=x.amax((1,2,3),keepdim=True)
            x=(x-minimum)/(maximum-minimum+1e-8)
            keep=list(range(len(y)))
            labels.extend(y[keep].tolist())
            for i,layer in enumerate(model.layers):
                if kind=='cnn' and i<model.num_cnn_layers:
                    z=layer.forward_ff(x)
                    f=torch.stack([F.normalize(m(z[:,c].flatten(1)),dim=1) for c,m in enumerate(layer.mapping)],dim=1)
                    refs=torch.stack(layer.ref).to(f.dtype)
                    scores=torch.einsum('bcd,ckd->bck',f,refs)
                    prediction=scores.sum(1).argmax(1);single=scores[:,0].argmax(1)
                    features[i].append(f[keep].numpy())
                    x=layer.activation(z)
                    if layer.pool is not None:x=layer.pool(x)
                else:
                    x=x.flatten(1);z=layer.forward(x);f=F.normalize(z,dim=1)
                    prediction=(f@layer.ref.to(f.dtype).T).argmax(1);single=prediction
                    features[i].append(f[keep].numpy());x=layer.hidden_features(x,training=False)
                full_correct[i]+=int((prediction==y).sum());selected_correct[i]+=int((single==y).sum())
    measured=100*full_correct/len(dataset)
    expected=np.asarray(saved['result']['layer_accuracy'])
    if not np.allclose(measured,expected,atol=.02):
        print(f'{kind}: re-evaluated checkpoint accuracy {measured}; saved training-time history {expected}',flush=True)
    arrays=dict(labels=np.asarray(labels),full_layer_accuracy=measured,training_history_accuracy=expected,
                displayed_readout_accuracy=100*selected_correct/len(dataset))
    for i,layer in enumerate(model.layers):
        arrays[f'features_{i}']=np.concatenate(features[i])
        refs=torch.stack(layer.ref).to(f.dtype) if isinstance(layer.ref,list) else layer.ref
        arrays[f'refs_{i}']=refs.numpy()
    return arrays


def _render_dd_features(data,kind,p,seed,out):
    """Use the AD renderers directly so both methods share the same style."""
    if len(data['labels']) != 10000:
        raise ValueError('Expected the full 10,000-image test set')
    cache=out/f'features_ffdd_p{p}_seed{seed}_full_test.npz'
    if kind=='mlp':
        arrays={'labels_0':data['labels'], 'layer_accuracy_0':data['displayed_readout_accuracy']}
        for i in range(6):
            arrays[f'features_0_{i}']=data[f'features_{i}']
            arrays[f'refs_0_{i}']=data[f'refs_{i}']
        render_features = si_mlp_features
    else:
        arrays=data
        render_features = si_cnn_features
    np.savez_compressed(cache,**arrays)
    render_features(cache=cache,tag=f'ffdd_p{p}',method_title=f'FF+DD (FFzero), P={p}',
                    seed=seed)


def si_dd_features_main(argv=None):
    """MLP and CNN FF+DD features with one direction per update."""
    parser=argparse.ArgumentParser(description='Extract and plot saved MNIST FF-DD features; inference only, no training.')
    parser.add_argument('--models',nargs='+',choices=['mlp','cnn'],default=['mlp','cnn'])
    parser.add_argument('--seed',type=int,default=0)
    args=parser.parse_args(argv)
    from benchmarks.sweep_layerwise_accuracy import code_hash
    for kind in args.models:
        folder=BASE/'ffzero_layerwise'/f'e100_w50_d5_c12_{code_hash()}'
        path=folder/f'MNIST_{kind}_ff_dd_seed{args.seed}.pt'
        if not path.exists():raise SystemExit(f'Missing checkpoint: {path}; no training started.')
        out=BASE/f'si_{kind}_features';out.mkdir(parents=True,exist_ok=True)
        digest=hashlib.sha256(path.read_bytes()+Path(__file__).read_bytes()).hexdigest()[:12]
        cache=out/f'features_ffdd_p1_seed{args.seed}_{digest}.npz'
        if cache.exists():
            with np.load(cache,allow_pickle=False) as data:arrays={k:data[k] for k in data.files}
        else:
            arrays=_capture_dd_features(path,kind);np.savez_compressed(cache,**arrays)
        _render_dd_features(arrays,kind,1,args.seed,out)


# ----------------------------------- SI: ResNet and Transformer features


def _extension_checkpoint(architecture,method,seed):
    if architecture=='transformer' and method=='ff_dd':
        folder=run_dir(BASE/'transformer_grouped_ffdd_frozen', 'extensions/sweep_transformer_grouped_dd.py')
    else:
        folder=run_dir(BASE/'si_ff_extensions', 'extensions/sweep_resnet_transformer.py')
    return folder/f'FashionMNIST_{architecture}_{method}_seed{seed}.pt'


def _extension_extract(path,device):
    # Deferred: this figure runs inference, the rest of the module does not.
    import torch
    from torch.nn import functional as F
    from torchvision import datasets, transforms
    from extensions.extension_models import ToyFF
    from extensions.sweep_resnet_transformer import MinMax
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if saved['result']['status']!='complete':raise ValueError(f'Incomplete _extension_checkpoint: {path}')
    c=saved['config']
    model=ToyFF(c['architecture'],c['seed'],base=c['base'],dimension=c['dimension'],depth=c['depth'],heads=c['heads'])
    model.load_state_dict(saved['state_dict'],strict=True);model.to(device).eval()
    dataset=datasets.FashionMNIST(str(ROOT/'datasets'),train=False,download=False,
                                 transform=transforms.Compose([transforms.ToTensor(),MinMax()]))
    if len(dataset)!=10000:raise ValueError('Expected full official test split')
    loader=torch.utils.data.DataLoader(dataset,batch_size=128,shuffle=False,num_workers=0)
    features=[[] for _ in model.stages];labels=[]
    with torch.inference_mode():
        for images,y in loader:
            values=images.to(device);labels.append(y.numpy())
            for i in range(len(model.stages)):
                f,values=model.stage_forward(values,i)
                features[i].append(F.normalize(f,dim=1).cpu().numpy())
    arrays={'labels':np.concatenate(labels),'sample_indices':np.arange(len(dataset)),
            '_extension_checkpoint':np.array(str(path)),'training_history_accuracy':np.array(saved['result']['layer_accuracy'])}
    scores=[]
    for i,chunks in enumerate(features):
        f=np.concatenate(chunks);r=getattr(model,f'references_{i}').cpu().numpy()
        if not np.isfinite(f).all():raise ValueError('Nonfinite features')
        arrays[f'features_{i}']=f;arrays[f'refs_{i}']=r
        scores.append(100*((f@r.T).argmax(1)==arrays['labels']).mean())
    arrays['accuracy']=np.array(scores)
    if not np.allclose(scores,arrays['training_history_accuracy'],atol=.03,rtol=0):
        print(f'Checkpoint inference differs from history: measured={scores}; history={arrays["training_history_accuracy"]}',flush=True)
    print(f'{c["architecture"]} {c["solver"]}: 10,000 samples; layer accuracies {scores}',flush=True)
    return arrays


def _render_extension_features(data,arch,method,seed,path):
    names=(['Stem']+[f'Residual block {i}' for i in range(1,5)]+['Output layer'] if arch=='resnet5'
           else ['Patch embedding','Encoder block 1','Encoder block 2','Output layer'])
    n=len(names);cols=3 if n==6 else 2
    plt.rcParams.update({'font.size':14,'axes.labelsize':16,'axes.titlesize':16,
                         'xtick.labelsize':13,'ytick.labelsize':13})
    fig,axes=plt.subplots(2,cols,figsize=(5.6*cols,13.5 if arch=='resnet5' else 12.5))
    metrics=[];labels=data['labels']
    if len(labels)!=10000:raise ValueError('Partial test cache is not allowed')
    for i,(name,ax) in enumerate(zip(names,axes.flat)):
        f=data[f'features_{i}'].astype(float);r=data[f'refs_{i}'].astype(float)
        center=f.mean(0);_,_,vt=np.linalg.svd(f-center,full_matrices=False);basis=vt[:2].T
        points=(f-center)@basis;refs=(r-center)@basis
        means=np.stack([f[labels==c].mean(0) for c in range(10)]);means=(means-center)@basis
        rc=(r.mean(0)-center)@basis
        for c,color in enumerate(COLORS):
            ax.scatter(*points[labels==c].T,color=color,s=5,alpha=.18,linewidths=0)
            ax.scatter(*means[c],s=100,facecolors='none',edgecolors=color,linewidths=2,zorder=5)
            ax.scatter(*refs[c],s=180,marker='*',color=color,edgecolors='black',linewidths=.7,zorder=6)
            ax.annotate(str(c),refs[c],xytext=(5,5),textcoords='offset points',fontsize=11,
                        bbox=dict(facecolor='white',alpha=.7,edgecolor='none',pad=.4),zorder=7)
        ax.scatter(0,0,marker='+',s=200,color='black',linewidths=2.4,zorder=8)
        ax.scatter(*rc,marker='x',s=120,color='black',linewidths=2.2,zorder=8)
        ax.set_title(f'{name}\nTest accuracy: {data["accuracy"][i]:.2f}%',fontweight='bold')
        ax.set_xlabel('Principal component 1');ax.set_ylabel('Principal component 2')
        xy=np.concatenate([points,refs,means,rc[None],np.zeros((1,2))]);lo=xy.min(0);hi=xy.max(0)
        mid=(lo+hi)/2;width=max(np.ptp(xy,axis=0).max()*1.18,1e-6)
        ax.set_xlim(mid[0]-width/2,mid[0]+width/2);ax.set_ylim(mid[1]-width/2,mid[1]+width/2)
        ax.set_box_aspect(1);ax.grid(linestyle=':',alpha=.25);ax.set_axisbelow(True)
        metrics.append(dict(stage=i+1,name=name,dimension=f.shape[1],test_samples=len(labels),
                            test_accuracy=float(data['accuracy'][i]),_extension_checkpoint=str(data['_extension_checkpoint'])))
    handles=[Line2D([],[],marker=m,linestyle='',color='black' if m in '+x' else 'gray',
                    markerfacecolor='none' if label=='Class means' else 'gray',markersize=10,label=label)
             for m,label in [('o','Test samples'),('o','Class means'),('*','Prototype vectors'),
                             ('+','Global data center'),('x','Reference center')]]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.045),ncol=3,frameon=True,fontsize=13)
    modelname='ResNet' if arch=='resnet5' else 'Transformer'
    training='FF+AD' if method=='ff_ad' else 'FF+DD, P=10'+(' (groupwise)' if arch=='transformer' else '')
    fig.suptitle(f'{modelname} features on FashionMNIST · {training}',fontsize=19,y=.995)
    fig.text(.5,.955,f'Seed {seed} · all 10,000 test samples · normalized local stage readouts',ha='center',fontsize=13)
    fig.text(.5,.018,'Separate PCA per panel; features and prototypes share its transform. Accuracy uses full-dimensional local readouts, without voting.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.13,1,.94),h_pad=4.5 if arch=='resnet5' else 3,w_pad=2)
    fig.savefig(path,dpi=300);plt.close(fig)
    with path.with_suffix('.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    print(path,flush=True)


def si_extension_features_main(argv=None):
    """Whole-test-set PCA of saved ResNet and Transformer FF models."""
    parser=argparse.ArgumentParser(description='Whole-test-set PCA of saved ResNet/Transformer FF models; inference only.')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--methods', nargs='+', choices=['ff_ad','ff_dd'], default=['ff_dd'])
    args=parser.parse_args(argv)
    out=BASE/'si_extension_features';out.mkdir(exist_ok=True)
    for arch in ['resnet5','transformer']:
        for method in args.methods:
            path=_extension_checkpoint(arch,method,args.seed)
            if not path.exists():raise FileNotFoundError(path)
            digest=hashlib.sha256(path.read_bytes()+Path(__file__).read_bytes()).hexdigest()[:12]
            stem=f'{arch}_fmnist_{method}_seed{args.seed}_full_test'
            cache=out/f'{stem}_{digest}.npz'
            if cache.exists():
                with np.load(cache,allow_pickle=False) as data:arrays={k:data[k] for k in data.files}
            else:
                arrays=_extension_extract(path,args.device);np.savez_compressed(cache,**arrays)
            _render_extension_features(arrays,arch,method,args.seed,out/f'{stem}_pca.png')


# ------------------------------------------- SI: the circular projection


_CIRCULAR_OUT = FIGURES_OUT / 'paper/si_features'

# The extension caches carry a code hash in the filename, so they are resolved
# when a panel is drawn rather than written down here.
SOURCES = ('mlp', 'cnn', 'resnet', 'transformer')

def source(kind):
    if kind in ('mlp', 'cnn'):
        return BASE / f'si_{kind}_features/features_ffdd_p1_seed0_full_test.npz'
    return run_file(BASE / 'si_extension_features',
                    'python core/plotting.py si-extension-features',
                    f'{"resnet5" if kind == "resnet" else kind}_fmnist_ff_dd_seed0_full_test_*.npz')


def circular_map(refs):
    classes = len(refs)
    angles = np.arange(classes) * 2 * np.pi / classes
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    center = refs.mean(0)
    basis = np.linalg.pinv(refs - center, rcond=1e-7) @ circle
    if not np.allclose((refs - center) @ basis, circle, atol=1e-5):
        raise ValueError('Prototypes cannot be mapped onto the circle')
    return center, basis


def draw_panel(ax, name, f, r, labels, star_size=170, mean_size=90, label_size=10, title_size=None,
               point_size=4, point_alpha=.18, link_width=1.1):
    """Draw one circular-projection feature panel (SI style); return the largest |coordinate| shown."""
    center, basis = circular_map(r)
    points = (f - center) @ basis
    stars = (r - center) @ basis
    means = np.stack([f[labels == c].mean(0) for c in range(10)])
    means = (means - center) @ basis
    data_center = (f.mean(0) - center) @ basis
    ring = 2 * (mean_size / 90) ** .5  # class-mean ring width, scaled with marker size
    for c, color in enumerate(COLORS):
        ax.scatter(*points[labels == c].T, s=point_size, color=color, alpha=point_alpha, linewidths=0, rasterized=True)
        ax.plot(*np.column_stack((means[c], stars[c])), color=color, lw=link_width, alpha=.8, zorder=4)
        ax.scatter(*means[c], s=mean_size, facecolors='none', edgecolors=color, linewidths=ring, zorder=5)
        ax.scatter(*stars[c], s=star_size, marker='*', color=color, edgecolors='black', linewidths=.7, zorder=6)
        ax.annotate(str(c), stars[c], xytext=(5, 5), textcoords='offset points', fontsize=label_size,
                    bbox=dict(facecolor='white', alpha=.7, edgecolor='none', pad=.3), zorder=7)
    ax.scatter(*data_center, marker='+', s=mean_size * 2.2, color='black', linewidths=2.4, zorder=8)
    ax.scatter(0, 0, marker='x', s=mean_size * 1.2, color='black', linewidths=2.2, zorder=8)
    accuracy = 100 * ((f @ r.T).argmax(1) == labels).mean()
    ax.set_title(f'{name}\nTest accuracy: {accuracy:.2f}%', fontweight='bold', fontsize=title_size)
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), '--', color='gray', alpha=.35, zorder=0)
    ax.set_box_aspect(1)
    ax.grid(linestyle=':', alpha=.25)
    ax.set_axisbelow(True)
    return float(np.abs(np.concatenate([points, stars, means])).max())


def legend_handles():
    return [Line2D([], [], marker='o', linestyle='', color='gray', markersize=5, label='Test samples'),
            Line2D([], [], marker='o', linestyle='', markerfacecolor='none', color='black', markersize=9, label='Class means'),
            Line2D([], [], marker='*', linestyle='', color='gray', markeredgecolor='black', markersize=12, label='Prototypes'),
            Line2D([], [], color='gray', lw=1.1, label='Mean–prototype links'),
            Line2D([], [], marker='+', linestyle='', color='black', markeredgewidth=2, markersize=12, label='Mean of test features'),
            Line2D([], [], marker='x', linestyle='', color='black', markeredgewidth=2, markersize=10, label='Mean of prototypes')]


def style_legend(leg):
    """Plain legend frame, as in the original SI feature figures."""
    return leg


def panels(kind):
    """Yield (title, features, prototypes, labels) for each displayed panel."""
    with np.load(source(kind), allow_pickle=False) as d:
        if kind == 'mlp':
            labels = d['labels_0']
            for i in range(6):
                name = f'Hidden layer {i + 1}' if i < 5 else 'Output layer'
                yield name, d[f'features_0_{i}'], d[f'refs_0_{i}'], labels
        elif kind == 'cnn':
            labels = d['labels']
            for i in range(2):
                for ch in range(3):
                    yield (f'Conv. layer {i + 1}, channel {ch + 1}',
                           d[f'features_{i}'][:, ch], d[f'refs_{i}'][ch], labels)
            yield 'Output layer', d['features_2'], d['refs_2'], labels
        else:
            labels = d['labels']
            names = (['Stem'] + [f'Residual block {i}' for i in range(1, 5)] + ['Output layer']
                     if kind == 'resnet' else
                     ['Patch embedding', 'Encoder block 1', 'Encoder block 2', 'Output layer'])
            for i, name in enumerate(names):
                yield name, d[f'features_{i}'], d[f'refs_{i}'], labels


# Shared SI panel style (original SI look: small faint points, compact markers).
PANEL_STYLE = dict(star_size=170, mean_size=90, label_size=11, title_size=17,
                   point_size=4, point_alpha=.18, link_width=1.1)


def format_panels(axes, rows_cols, extent):
    """Shared limits (10% beyond the data), integer ticks and labels on every panel."""
    lim = extent * 1.1
    ticks = np.arange(-np.floor(lim), np.floor(lim) + 1)
    for ax in axes:
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.tick_params(labelsize=14)
        ax.set_xlabel('Circular coordinate 1', fontsize=16)
        ax.set_ylabel('Circular coordinate 2', fontsize=16)


def _render_circular(kind):
    items = [(n, f.astype(float), r.astype(float), l) for n, f, r, l in panels(kind)]
    if any(len(l) != 10000 for *_, l in items):
        raise ValueError('Partial test cache')
    n = len(items)
    cols = 2 if n == 4 else 3
    rows = int(np.ceil(n / cols))
    # Layout in inches: 4.1-in panels, 5.0-in column pitch, room for titles and labels.
    P, pitch, row_gap, b_in, top = 4.1, 5.4, 1.6, 1.5, 1.0
    W = 19.0
    H = b_in + rows * P + (rows - 1) * row_gap + top
    fig = plt.figure(figsize=(W, H))
    axes, places = [], []
    for k in range(n):
        row, col = divmod(k, cols)
        in_row = min(cols, n - row * cols)  # a short last row is centred
        x = W / 2 + (col - (in_row - 1) / 2) * pitch + .25  # room for y-labels
        y0 = b_in + (rows - 1 - row) * (P + row_gap)
        axes.append(fig.add_axes([(x - P / 2) / W, y0 / H, P / W, P / H]))
        places.append((row, col))
    extent = max(draw_panel(ax, name, f, r, labels, **PANEL_STYLE) for ax, (name, f, r, labels) in zip(axes, items))
    format_panels(axes, places, extent)
    style_legend(fig.legend(handles=legend_handles(), loc='lower center', ncol=6, frameon=True, fontsize=17, columnspacing=1.3, handletextpad=.5,
                            bbox_to_anchor=(.5, .05 / H)))
    _CIRCULAR_OUT.mkdir(parents=True, exist_ok=True)
    stem = {'mlp': 'mlp_layerwise_features', 'cnn': 'cnn_layerwise_features',
            'resnet': 'resnet_layerwise_features', 'transformer': 'transformer_layerwise_features'}[kind]
    for suffix in ('png', 'pdf'):
        fig.savefig(_CIRCULAR_OUT / f'{stem}.{suffix}', dpi=300)
    plt.close(fig)
    print(_CIRCULAR_OUT / f'{stem}.png', [round(100 * ((f @ r.T).argmax(1) == l).mean(), 2) for _, f, r, l in items])


def si_circular_features_main(argv=None):
    """Layerwise features in the prototype-defined circular projection."""
    _no_options(argv, 'si-circular-features', 'Layerwise features in the prototype-defined circular projection.')
    for kind in SOURCES:
        _render_circular(kind)

# ----------------------------- SI: shared against independent prototypes

def _sharing():
    """The prototype-sharing sweep, whose records this figure reads."""
    import sweep_mlp_prototype_sharing
    return sweep_mlp_prototype_sharing


def _capture_shared(model, loader, per_class):
    import numpy as np
    import torch

    # A deterministic balanced subset of the official test split; never train on it.
    counts = [0] * 10
    images, labels = [], []
    for x, y in loader:
        for sample, target in zip(x, y):
            digit = int(target)
            if counts[digit] < per_class:
                images.append(sample)
                labels.append(digit)
                counts[digit] += 1
        if min(counts) >= per_class:
            break
    if min(counts) < per_class:
        raise ValueError(f'Not enough test samples per class: {counts}')
    features = [[] for _ in model.layers]
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        for x in torch.stack(images).split(256):
            x = x.to(device)
            for i, layer in enumerate(model.layers):
                z = layer.forward(x)
                features[i].append(torch.nn.functional.normalize(z, dim=1).cpu().numpy())
                if i < len(model.layers) - 1:
                    x = layer.hidden_features(x, training=False)
    return dict(features=[np.concatenate(v) for v in features],
                refs=[layer.ref.detach().cpu().numpy() for layer in model.layers],
                labels=np.asarray(labels))


def train_capture(args, mode, seed):
    import training_harness
    from train_one_classification import build_options

    options = build_options(argparse.Namespace(
        dataset='MNIST', model='mlp', width=50, depth=5, seed=seed,
        epochs=args.epochs, batch_size=256, learning_rate=0.001,
        epsilon=0.001, directions=1, train_size=60000, solver='ff_ad',
        device=args.device, num_workers=args.num_workers))
    options['save_artifacts'] = False
    original_refs, original_solver = training_harness.ref_vectors, training_harness.solver
    captured = {}
    checkpoint = {}

    def solver_with_capture(train_loader, test_loader, opt):
        result = original_solver(train_loader, test_loader, opt)
        captured.update(_capture_shared(result[0], test_loader, args.samples_per_class))
        checkpoint['state_dict'] = {k: v.detach().cpu().clone()
                                    for k, v in result[0].state_dict().items()}
        checkpoint['options'] = {k: (sorted(v) if isinstance(v, set) else v)
                                 for k, v in opt.items() if k not in ('logger', 'ref')}
        checkpoint['references'] = {k: v.detach().cpu().clone() for k, v in opt['ref'].items()}
        return result

    training_harness.ref_vectors = _sharing().reference_factory(original_refs, mode)
    training_harness.solver = solver_with_capture
    try:
        result = training_harness.main(options)
    finally:
        training_harness.ref_vectors = original_refs
        training_harness.solver = original_solver
    captured['accuracy'] = result['final_vote_accuracy_all'][0]
    history = result['test_accuracy_all'][0]
    captured['layer_accuracy'] = [float(history[f'layer_{i}'][-1]) for i in range(6)]
    if getattr(args, 'checkpoint_path', None):
        import torch
        checkpoint.update(format_version=1, mode=mode, seed=seed,
                          fingerprint=args.checkpoint_fingerprint,
                          feature_space='unit-normalized pre-ReLU',
                          feature_split='balanced official test subset',
                          captured={k: ([torch.as_tensor(x) for x in v] if k in ('features', 'refs')
                                        else torch.as_tensor(v) if k == 'labels' else v)
                                    for k, v in captured.items()})
        temporary = args.checkpoint_path.with_suffix('.tmp.pt')
        torch.save(checkpoint, temporary)
        temporary.replace(args.checkpoint_path)
        print(f'Saved model and sampled features: {args.checkpoint_path}', flush=True)
    return captured




def load_checkpoint_features(path, fingerprint, mode, seed):
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if (checkpoint.get('fingerprint') != fingerprint or checkpoint.get('mode') != mode
            or checkpoint.get('seed') != seed or 'state_dict' not in checkpoint):
        raise ValueError(f'Incompatible checkpoint: {path}')
    return {k: ([x.numpy() for x in v] if k in ('features', 'refs')
                else v.numpy() if k == 'labels' else v)
            for k, v in checkpoint['captured'].items()}


def _render_shared(pair, seed, epochs, destination, clear=False, circular=False):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # Keep shared references in one coordinate system even in the clearer view.
    # Independent-layer views have different axes and are explicitly labelled.
    if clear:
        groups = [[(0, i)] for i in range(5)] + [[(1, i) for i in range(5)]]
    else:
        groups = [[(r, i) for r in range(2) for i in range(5)]]
    groups.append([(0, 5), (1, 5)])
    bases = {}
    for group in groups:
        pooled = np.concatenate([pair[r]['features'][i] for r, i in group])
        center = pooled.mean(axis=0)
        _, _, vt = np.linalg.svd(pooled - center, full_matrices=False)
        for key in group:
            bases[key] = center, vt[:2].T
    if circular:
        # Reference-only linear maps: no fitting, centering or rotation to data.
        angles = np.arange(10) * (2 * np.pi / 10)
        circle = np.column_stack((np.cos(angles), np.sin(angles)))
        for r, row in enumerate(pair):
            for i, ref in enumerate(row['refs']):
                origin = ref.mean(axis=0)
                transform = np.linalg.pinv(ref - origin) @ circle
                if not np.allclose((ref - origin) @ transform, circle, atol=1e-6):
                    raise ValueError('References cannot be mapped to the canonical circle')
                bases[r, i] = origin, transform
        groups = [[(r, i) for r in range(2) for i in range(6)]]
    fig, axes = plt.subplots(2, 6, figsize=(26, 13))
    colors = plt.get_cmap('tab10')
    projected = {}
    for r, row in enumerate(pair):
        for i in range(6):
            center, basis = bases[r, i]
            features = (row['features'][i] - center) @ basis
            refs = (row['refs'][i] - center) @ basis
            projected[r, i] = features, refs
            ax = axes[r, i]
            # Classify in the original feature space, never in the 2-D PCA view.
            predictions = (row['features'][i] @ row['refs'][i].T).argmax(axis=1)
            correct = predictions == row['labels']
            layer_accuracy = 100 * correct.mean()
            metrics = center_metrics(row['features'][i], row['labels'], row['refs'][i])
            data_center = (metrics['global_mean'] - center) @ basis
            reference_center = (row['refs'][i].mean(axis=0) - center) @ basis
            ax.scatter(*data_center, marker='+', s=130, color='black', linewidths=2, zorder=6)
            ax.scatter(*reference_center, marker='x', s=65, color='black', zorder=6)
            class_cells = []
            for digit in range(10):
                mask = row['labels'] == digit
                class_accuracy = f'{100 * correct[mask].mean():.1f}%' if mask.any() else 'N/A'
                class_cells.append(f'{digit}: {class_accuracy}')
                points = features[mask]
                if mask.any():
                    ax.scatter(*points.mean(axis=0), marker='o', s=65,
                               facecolors='none', edgecolors=[colors(digit)], linewidths=2, zorder=5)
                ax.scatter(*points.T, s=10, color=colors(digit), alpha=0.4, rasterized=True)
                ax.scatter(*refs[digit], s=150, marker='*', color=colors(digit),
                           edgecolors='black', linewidths=0.7, zorder=4)
                ax.annotate(str(digit), refs[digit], xytext=(4, 4),
                            textcoords='offset points', fontsize=10, fontweight='bold',
                            bbox=dict(facecolor='white', alpha=0.75, edgecolor='none', pad=0.5),
                            zorder=5)
            title = f'Hidden {i + 1} (50)' if i < 5 else 'Output (10)'
            basis_label = ('Layer-specific PCA' if clear and r == 0 and i < 5
                           else 'Common hidden PCA' if i < 5 else 'Common output PCA')
            if circular:
                basis_label = 'Canonical circular coordinates'
            title += f'\nLayer acc: {layer_accuracy:.2f}% (shown samples)'
            title += f'\nData/reference center offset: {metrics["center_offset"]:.3f}'
            if 'layer_accuracy' in row:
                title += f'\nFull-test layer acc: {row["layer_accuracy"][i]:.2f}%'
            ax.set_title(f'{title}\n{basis_label}', fontsize=10)
            table = ax.table(cellText=[class_cells[:5], class_cells[5:]],
                             cellLoc='center', bbox=[0, -0.34, 1, 0.20])
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            for digit in range(10):
                cell = table[digit // 5, digit % 5]
                cell.set_facecolor((*colors(digit)[:3], 0.14))
                cell.set_edgecolor('white')
                cell.get_text().set_fontweight('bold')
            ax.set_aspect('equal', adjustable='box')
            ax.grid(alpha=0.15)
            ax.set_xlabel('Canonical coordinate 1' if circular else 'PC 1')
        mode = 'Independent' if r == 0 else 'Shared hidden'
        axis_name = 'Canonical coordinate 2' if circular else 'PC 2'
        axes[r, 0].set_ylabel(f'{mode} · full-test vote acc {row["accuracy"]:.2f}%\n{axis_name}')
    for group in groups:
        points = np.concatenate([v for key in group for v in projected[key]])
        low, high = points.min(axis=0), points.max(axis=0)
        midpoint = (low + high) / 2
        radius = max(float((high - low).max()) * 0.58, 0.01)
        for r, i in group:
            axes[r, i].set_xlim(midpoint[0] - radius, midpoint[0] + radius)
            axes[r, i].set_ylim(midpoint[1] - radius, midpoint[1] + radius)
    handles = [Line2D([], [], marker='o', linestyle='', color=colors(d), label=str(d))
               for d in range(10)]
    handles.append(Line2D([], [], marker='*', linestyle='', color='gray',
                          markeredgecolor='black', markersize=11, label='Reference'))
    handles.extend([Line2D([], [], marker='o', markerfacecolor='none', linestyle='',
                           color='black', label='Class mean'),
                    Line2D([], [], marker='+', linestyle='', color='black', label='Global data mean'),
                    Line2D([], [], marker='x', linestyle='', color='black', label='Reference mean')])
    fig.legend(handles=handles, loc='lower center', ncol=7, frameon=False)
    explanation = ('Independent hidden layers: separate PCA axes; shared hidden layers: one basis and scale'
                   if clear else 'Common PCA axes across hidden layers and conditions; separate output PCA')
    if circular:
        explanation = ('Reference-only linear maps to a fixed unit circle; common axes and scale · '
                       '2D distances do not preserve original geometry')
    fig.suptitle(f'MNIST FF+AD · seed {seed} · {epochs} epochs/layer\n'
                 'Unit-normalized pre-ReLU features and reference vectors · held-out test samples\n'
                 + explanation + ' (2D projection)\n'
                 + f'Class tables: accuracy within each true digit on {len(pair[0]["labels"])} shown samples; predictions use original feature space')
    # Reserve room below each panel for its class table and above for its title.
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.16, top=0.79,
                        wspace=0.30, hspace=0.90)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def center_metrics(features, labels, refs):
    """Euclidean centroid statistics in the original unit-normalized feature space."""
    import numpy as np
    global_mean = features.mean(axis=0)
    class_means = np.stack([features[labels == k].mean(axis=0) for k in range(10)])
    return dict(global_mean=global_mean,
                center_offset=float(np.linalg.norm(global_mean - refs.mean(axis=0))),
                class_radius=np.linalg.norm(class_means - global_mean, axis=1),
                point_radius=float(np.sqrt(np.mean(np.sum((features - global_mean) ** 2, axis=1)))))


def render_center_metrics(pair, seed, destination):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    records = []
    for r, (row, name) in enumerate(zip(pair, ('Independent', 'Shared hidden'))):
        metrics = [center_metrics(x, row['labels'], refs)
                   for x, refs in zip(row['features'], row['refs'])]
        for digit in range(10):
            axes[0, r].plot(range(1, 7), [m['class_radius'][digit] for m in metrics],
                            'o-', label=str(digit), color=plt.get_cmap('tab10')(digit))
        axes[0, r].set_title(f'{name}: class mean distance from global mean')
        axes[0, r].set_ylabel('Euclidean distance')
        axes[0, r].legend(title='Digit', ncol=5, fontsize=8)
        axes[1, 0].plot(range(1, 7), [m['center_offset'] for m in metrics], 'o-', label=name)
        axes[1, 1].plot(range(1, 7), [m['point_radius'] for m in metrics], 'o-', label=name)
        for layer, m in enumerate(metrics, 1):
            for digit in range(10):
                records.append(dict(condition=name, seed=seed, layer=layer, digit=digit,
                    class_mean_to_global_mean=float(m['class_radius'][digit]),
                    global_mean_to_reference_mean=m['center_offset'],
                    datapoint_rms_to_global_mean=m['point_radius'], sample_count=len(row['labels'])))
    axes[1, 0].set_title('Global data mean distance from reference mean (≈ 0)')
    axes[1, 1].set_title('RMS datapoint distance from global data mean')
    for ax in axes.flat:
        ax.set_xticks(range(1, 7), ['H1', 'H2', 'H3', 'H4', 'H5', 'Out'])
        ax.set_xlabel('Layer')
        ax.set_ylabel('Euclidean distance')
        ax.grid(alpha=0.2)
    for ax in axes[1]:
        ax.legend()
    fig.suptitle(f'Seed {seed} · {len(pair[0]["labels"])} plotted test samples\n'
                 'Distances in original unit-normalized feature space, before PCA')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    with destination.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def save_features(path, pair):
    """Cache only plotted samples and references, not model weights or training logs."""
    import numpy as np
    arrays = {}
    for r, row in enumerate(pair):
        arrays[f'labels_{r}'] = row['labels']
        arrays[f'accuracy_{r}'] = row['accuracy']
        if 'layer_accuracy' in row:
            arrays[f'layer_accuracy_{r}'] = row['layer_accuracy']
        for i in range(6):
            arrays[f'features_{r}_{i}'] = row['features'][i]
            arrays[f'refs_{r}_{i}'] = row['refs'][i]
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def load_features(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as arrays:
        pair = [dict(labels=arrays[f'labels_{r}'], accuracy=float(arrays[f'accuracy_{r}']),
                     features=[arrays[f'features_{r}_{i}'] for i in range(6)],
                     refs=[arrays[f'refs_{r}_{i}'] for i in range(6)]) for r in range(2)]
        for r, row in enumerate(pair):
            if f'layer_accuracy_{r}' in arrays:
                row['layer_accuracy'] = arrays[f'layer_accuracy_{r}'].copy()
        return pair


def render_layer_accuracy(pair, seed, epochs, destination):
    """Plot each layer's own classifier, not cumulative majority voting."""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    full_test = all('layer_accuracy' in row for row in pair)
    fig, ax = plt.subplots(figsize=(9, 5))
    for row, label, marker in zip(pair, ('Independent references', 'Shared hidden references'), ('o', 's')):
        if full_test:
            accuracy = np.asarray(row['layer_accuracy'])
        else:
            # Legacy feature caches contain only the balanced visualization subset.
            accuracy = np.asarray([100 * np.mean((features @ refs.T).argmax(axis=1) == row['labels'])
                                   for features, refs in zip(row['features'], row['refs'])])
        if accuracy.shape != (6,) or not np.isfinite(accuracy).all():
            raise ValueError('Missing or invalid layer accuracies')
        line, = ax.plot(range(1, 7), accuracy, marker=marker, linewidth=2, label=label)
        for layer, score in enumerate(accuracy, 1):
            ax.annotate(f'{score:.2f}', (layer, score), xytext=(0, 9 if marker == 'o' else -15),
                        textcoords='offset points', ha='center', fontsize=8, color=line.get_color())
    scope = ('Full test set: 10,000 images' if full_test
             else f'Visualization subset: {len(pair[0]["labels"])} test images (not full-test accuracy)')
    ax.set_title(f'MNIST FF+AD · seed {seed} · {epochs} epochs/layer\n{scope}')
    ax.set_xticks(range(1, 7), [f'Hidden {i}' for i in range(1, 6)] + ['Output'])
    ax.set_xlabel('Layer')
    ax.set_ylabel('Individual-layer test accuracy (%)')
    ax.margins(y=0.25)
    ax.grid(axis='y', alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def render_layer_accuracy_boxplot(seed_pairs, epochs, destination):
    """Full-test distributions over seeds; both conditions use unshifted layer positions."""
    import csv
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(10, 7))
    positions = np.arange(1, 7)
    records, handles = [], []
    for r, (label, color) in enumerate(zip(
            ('Independent prototype vectors', 'Shared prototype vectors'), ('tab:blue', 'tab:orange'))):
        values = np.asarray([pair[r].get('layer_accuracy', []) for pair in seed_pairs.values()])
        if (values.shape != (len(seed_pairs), 6) or not np.isfinite(values).all()
                or np.any((values < 0) | (values > 100))):
            raise ValueError('Boxplot requires full-test layer accuracies for every requested seed')
        ax.boxplot(values, positions=positions, widths=0.25, patch_artist=True,
                   showfliers=False, boxprops=dict(facecolor=color, edgecolor=color, alpha=0.25),
                   whiskerprops=dict(color=color), capprops=dict(color=color),
                   medianprops=dict(color=color, linewidth=2))
        ax.scatter(np.tile(positions, len(seed_pairs)), values.ravel(),
                   marker='o' if r == 0 else 'x', color=color, s=25, alpha=0.7, zorder=3)
        marker = 'o' if r == 0 else 's'
        ax.plot(positions, np.median(values, axis=0), color=color,
                marker=marker, linewidth=2, markersize=7, zorder=4)
        handles.append(Line2D([0], [0], color=color, marker=marker,
                              linewidth=2, markersize=7, label=label))
        for seed, row in zip(seed_pairs, values):
            records.extend(dict(seed=seed, condition=label, layer=layer,
                                test_accuracy_percent=float(score), test_size=10000)
                           for layer, score in enumerate(row, 1))
    ax.set_xticks(positions, [str(i) for i in range(1, 6)] + ['Output'])
    ax.set_xlabel('Hidden layer', fontsize=21)
    ax.set_ylabel('Test accuracy (%)', fontsize=21)
    ax.tick_params(axis='both', labelsize=18)
    ax.set_title('MLP for MNIST', fontsize=23, fontweight='normal')
    ax.legend(handles=handles, fontsize=18)
    ax.grid(alpha=0.2)
    ax.margins(y=0.18)
    fig.tight_layout()
    fig.savefig(destination, dpi=300)
    plt.close(fig)
    with destination.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def shared_simplex_main(argv=None):
    """Shared against independent prototype features."""
    p = argparse.ArgumentParser(description='Train paired FF+AD models and plot held-out features with their simplex references.')
    p.add_argument('--device', default='cuda:1')
    p.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--samples-per-class', type=int, default=100)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--plot-only', action='store_true', help='Use cached features; never train')
    p.add_argument('--accuracy-only', action='store_true', help='Only _render_shared accuracy plots, skipping PCA and center plots')
    p.add_argument('--feature-cache', type=Path, help='Replot a specific saved feature NPZ without training')
    p.add_argument('--output-dir', type=Path,
                   default=_sharing().ROOT / 'results/experiments/mnist_shared_simplex')
    args = p.parse_args(argv)
    if args.feature_cache:
        import re
        match = re.search(r'_e(\d+)_seed(\d+)_', args.feature_cache.name)
        if not match:
            p.error('Feature cache filename must contain _e<EPOCHS>_seed<SEED>_')
        epochs, seed = map(int, match.groups())
        destination = args.feature_cache.with_name(args.feature_cache.stem + '_layer_accuracy.png')
        pair = load_features(args.feature_cache)
        render_layer_accuracy(pair, seed, epochs, destination)
        _render_shared(pair, seed, epochs, args.feature_cache.with_suffix('.png'))
        clear_path = args.feature_cache.with_name(args.feature_cache.stem + '_clear.png')
        _render_shared(pair, seed, epochs, clear_path, clear=True)
        circular_path = args.feature_cache.with_name(args.feature_cache.stem + '_circular.png')
        _render_shared(pair, seed, epochs, circular_path, circular=True)
        print(f'Canonical circular plot: {circular_path}')
        render_center_metrics(pair, seed, args.feature_cache.with_name(args.feature_cache.stem + '_centers.png'))
        print(f'PCA plots: {args.feature_cache.with_suffix(".png")} and {clear_path}')
        print(f'Layer accuracy plot: {destination}')
        return
    if args.epochs < 1 or not 1 <= args.samples_per_class <= 892 or args.num_workers < 0:
        p.error('Positive epochs, 1–892 samples per class, and nonnegative workers required')
    if any(seed < 0 for seed in args.seeds):
        p.error('Seeds must be nonnegative')
    # Changing the plot should not force another training run.
    source = Path(__file__).read_text()
    training_source = '\n'.join(ast.get_source_segment(source, node)
                                for node in ast.parse(source).body
                                if isinstance(node, ast.FunctionDef)
                                and node.name in ('_capture_shared', 'train_capture'))
    fingerprint = hashlib.sha256((_sharing().code_hash() + training_source).encode()).hexdigest()[:12]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_pairs = {}
    for seed in dict.fromkeys(args.seeds):
        path = args.output_dir / (f'features_ff_ad_e{args.epochs}_seed{seed}_'
                                  f'n{args.samples_per_class}_{fingerprint}.png')
        cache = path.with_suffix('.npz')
        checkpoints = [path.with_name(path.stem + f'_{mode}.pt') for mode in _sharing().MODES]
        if cache.exists() and (args.plot_only or all(p.exists() for p in checkpoints)):
            pair = load_features(cache)
            print(f'Using cached features: {cache}', flush=True)
        elif args.plot_only:
            raise FileNotFoundError(f'No feature cache: {cache}. Existing PNGs cannot reconstruct features.')
        else:
            pair = []
            for mode, checkpoint_path in zip(_sharing().MODES, checkpoints):
                if checkpoint_path.exists():
                    pair.append(load_checkpoint_features(checkpoint_path, fingerprint, mode, seed))
                    print(f'Using saved model/features: {checkpoint_path}', flush=True)
                else:
                    print(f'Training {mode}, seed {seed}: model checkpoint missing', flush=True)
                    args.checkpoint_path = checkpoint_path
                    args.checkpoint_fingerprint = fingerprint
                    pair.append(train_capture(args, mode, seed))
            save_features(cache, pair)
        seed_pairs[seed] = pair
        if args.accuracy_only:
            continue
        _render_shared(pair, seed, args.epochs, path)
        clear_path = path.with_name(path.stem + '_clear.png')
        _render_shared(pair, seed, args.epochs, clear_path, clear=True)
        circular_path = path.with_name(path.stem + '_circular.png')
        _render_shared(pair, seed, args.epochs, circular_path, circular=True)
        print(f'Canonical circular plot: {circular_path}', flush=True)
        accuracy_path = path.with_name(path.stem + '_layer_accuracy.png')
        render_layer_accuracy(pair, seed, args.epochs, accuracy_path)
        render_center_metrics(pair, seed, path.with_name(path.stem + '_centers.png'))
        print(f'Plot: {path}', flush=True)
        print(f'Clear plot: {clear_path}', flush=True)
        print(f'Layer accuracy plot: {accuracy_path}', flush=True)
    if len(seed_pairs) > 1:
        seed_tag = '_'.join(map(str, seed_pairs))
        boxplot_path = args.output_dir / (f'layer_accuracy_boxplot_e{args.epochs}_'
                                           f'seeds{seed_tag}_{fingerprint}.png')
        render_layer_accuracy_boxplot(seed_pairs, args.epochs, boxplot_path)
        print(f'Layer accuracy boxplot: {boxplot_path}', flush=True)
    elif args.accuracy_only:
        render_layer_accuracy(pair, seed, args.epochs, path.with_name(path.stem + '_layer_accuracy.png'))


# -------------------------------------------------- ONN: Figure 5 panels


PAPER_ONN = ROOT / 'results/onn_hardware_14x14_l3_e100_seed0_centered_readout_v2'


# ------------------------------------------ ONN: Figure 5b accuracy bars


_ACCURACY_BAR_OUT = FIGURES_OUT / 'onn/comparison'

def onn_accuracy_bar_main(argv=None):
    """Figure 5b accuracy bars, and the JSON that panel reads."""
    _no_options(argv, 'onn-accuracy-bar',
                'Figure 5b accuracy bars, and the JSON that panel reads.')
    records=[]
    run=PAPER_ONN
    for method in ['bp_ad','bp_dd','ff_ad','ff_dd']:
        if method.startswith('bp'):
            mode='Original BP class-current accuracy; centred features are diagnostic only'
        else:
            mode='Centred electronic FF readout with matching simplex'
        source=run/method/'complete.json'
        if not source.exists():
            raise SystemExit(f'Missing {source.relative_to(ROOT)}. Run bash runs/run.sh onn --method all first.')
        data=json.loads(source.read_text())
        print(f'{method}: {data["test_accuracy_percent"]:.2f}% from {source.relative_to(ROOT)}',flush=True)
        records.append(dict(method=method,accuracy_percent=data['test_accuracy_percent'],source=str(source.relative_to(ROOT)),readout=mode))
    # After the records: a run that stops for want of a trained ONN should
    # not leave an empty folder behind.
    _ACCURACY_BAR_OUT.mkdir(parents=True,exist_ok=True)
    colors=['#17B9CC','#237FB5','#FF8515','#D92323'];values=[r['accuracy_percent'] for r in records]
    for theme in ['light','dark']:
        dark=theme=='dark';bg='#05070f' if dark else 'white';fg='#e8eeff' if dark else '#222222'
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':16,'axes.labelsize':17,'axes.titlesize':18,'xtick.labelsize':16,'ytick.labelsize':15,'svg.fonttype':'none'})
        fig,ax=plt.subplots(figsize=(8.6,6.1),layout='constrained',facecolor=bg);ax.set_facecolor(bg)
        x=np.arange(4);ax.bar(x,[100]*4,width=.6,color='#202637' if dark else '#ececec',zorder=1)
        bars=ax.bar(x,values,width=.6,color=colors,zorder=3)
        for bar,value,color in zip(bars,values,colors):ax.annotate(f'{value:.2f}%',(bar.get_x()+bar.get_width()/2,value),xytext=(0,7),textcoords='offset points',ha='center',color=color,fontsize=16,weight='bold')
        ax.set_xticks(x,['BP+AD','BP+DD','FF+AD','FF+DD\n(FFzero)']);ax.set_yticks([0,25,50,75,100],[f'{v}%' for v in [0,25,50,75,100]])
        ax.set_ylim(0,110);ax.set_xlim(-.6,3.6);ax.set_ylabel('Test accuracy',color=fg)
        ax.set_title('MNIST test accuracy',weight='bold',color=fg,pad=18)
        ax.tick_params(colors=fg,length=0,pad=9);ax.grid(axis='y',ls=':',alpha=.4,color='#8490a8');ax.set_axisbelow(True)
        for spine in ax.spines.values():spine.set_visible(False)
        fig.get_layout_engine().set(rect=(0,.1,1,1))
        fig.text(.5,.025,'14 × 14 inputs · 3 optical layers · DD: P = 1\nFF: centred readout; BP: original class-current readout',ha='center',color=fg,fontsize=12)
        for ext in ['png','svg']:fig.savefig(_ACCURACY_BAR_OUT/f'mnist_accuracy_bar_{theme}.{ext}',dpi=400,bbox_inches='tight',facecolor=bg)
        plt.close(fig)
    (_ACCURACY_BAR_OUT/'mnist_accuracy_bar_data.json').write_text(json.dumps({'input_size':14,'n_layers':3,'dd_directions':1,'seed':0,'test_samples':10000,'results':records},indent=2))
    collection=ROOT/'results/onn_centered_14x14_figures/00_comparison'
    collection.mkdir(parents=True,exist_ok=True)
    for file in _ACCURACY_BAR_OUT.glob('mnist_accuracy_bar_*'):
        if file.is_file():shutil.copy2(file,collection/file.name)
    page=collection.parent/'index.html'
    if page.exists():
        s=page.read_text();marker='<!-- centred_accuracy_bar -->'
        if marker not in s:
            addition=marker+'<figure><a href="00_comparison/mnist_accuracy_bar_light.png"><img loading="lazy" src="00_comparison/mnist_accuracy_bar_light.png"></a><figcaption>Updated MNIST accuracy bar (light)</figcaption></figure><figure><a href="00_comparison/mnist_accuracy_bar_dark.png"><img loading="lazy" src="00_comparison/mnist_accuracy_bar_dark.png"></a><figcaption>Updated MNIST accuracy bar (dark)</figcaption></figure>'
            s=s.replace('<h2>00_comparison</h2>','<h2>00_comparison</h2>'+addition);page.write_text(s)
    print(_ACCURACY_BAR_OUT/'mnist_accuracy_bar_light.png')
    print([(r['method'],r['accuracy_percent']) for r in records])


# ------------------------------------------------------------------- CLI
FIGURES = {
    'onn-benchmark': onn_benchmark_main,
    'classification': classification_main,
    'regression': regression_main,
    'si-transformer': si_transformer_main,
    'si-resnet': si_resnet_main,
    'dd-directions': dd_directions_main,
    'si-dd-features': si_dd_features_main,
    'si-extension-features': si_extension_features_main,
    'si-circular-features': si_circular_features_main,
    'shared-simplex': shared_simplex_main,
    'onn-accuracy-bar': onn_accuracy_bar_main,
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('--list', '-l', '--help', '-h'):
        print('Usage: python core/plotting.py <figure> [options]\n\nFigures:')
        for name, function in FIGURES.items():
            summary = (function.__doc__ or '').strip().split('\n')[0]
            print(f'  {name:<16} {summary}')
        return 0 if argv else 1
    if argv[0] not in FIGURES:
        print(f'Unknown figure {argv[0]!r}. Try --list.', file=sys.stderr)
        return 2
    FIGURES[argv[0]](argv[1:])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
