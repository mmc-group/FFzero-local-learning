#!/usr/bin/env python3
"""Five-seed DD direction sweep for the benchmark MNIST or Fashion-MNIST MLP."""
# sibling experiment folders on sys.path, so this script also runs directly
import sys as _sys, pathlib as _pathlib
_R = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_R)] + [str(_R / _f) for _f in (
    'core', 'benchmarks', 'mlp', 'cnn', 'regression',
    'comparison', 'extensions', 'onn', 'figures')]
import argparse
import itertools
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BENCHMARKS = ROOT / 'benchmarks'
from results_store import read_rows, save_rows
from sweep_classification import TRAINING_CODE_SHA256


def expected(solver, directions, seed, epochs, dataset='FashionMNIST'):
    return dict(dataset=dataset, model='mlp', solver=solver, width=50, depth=5,
                seed=seed, epochs=epochs, completed_epochs=epochs, batch_size=256,
                learning_rate=.001, dd_epsilon=.001, dd_directions=directions,
                train_size=60000, test_size=10000, paper_legacy=True,
                training_code_sha256=TRAINING_CODE_SHA256, status='complete')


def recover(config, sources):
    matches = []
    for source in sources:
        for row in read_rows(source):
            if all(row.get(k) == v for k, v in config.items()):
                value = row.get('test_accuracy_percent', float('nan'))
                if math.isfinite(value) and 0 <= value <= 100:
                    matches.append(row)
    if matches and any(abs(r['test_accuracy_percent']-matches[0]['test_accuracy_percent']) > 1e-6 for r in matches):
        raise ValueError(f'Conflicting completed results: {config}')
    return matches[0] if matches else None


def plot(records, args, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(figsize=(10, 6))
    def values(solver, p):
        return [records[solver, p, s]['test_accuracy_percent'] for s in args.seeds]
    for solver, color, label in [('ff_dd', '#0072B2', 'FF+DD'), ('bp_dd', '#D55E00', 'BP+DD')]:
        groups = [values(solver, p) for p in args.directions]
        ax.boxplot(groups, positions=args.directions, widths=.35, manage_ticks=False,
                   showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=color, edgecolor=color, alpha=.2),
                   medianprops=dict(color=color), whiskerprops=dict(color=color), capprops=dict(color=color))
        ax.plot(args.directions, np.median(groups, axis=1), 'o-', color=color, label=label)
        for p, group in zip(args.directions, groups):
            ax.scatter([p]*len(group), group, color=color, s=16, alpha=.6)
    for solver, color, label in [('ff_ad', '#0072B2', 'FF+AD'), ('bp_ad', '#D55E00', 'BP+AD')]:
        group = values(solver, 1)
        lo, hi = np.percentile(group, [25, 75])
        ax.axhspan(lo, hi, color=color, alpha=.10)
        ax.axhline(np.median(group), color=color, linestyle='--', label=label+' median / IQR')
    ax.set(xlabel='Number of DD directions per update', ylabel='Test accuracy (%)',
           title=f'{args.dataset} · MLP: 5 hidden layers × 50\n{len(args.seeds)} seeds · {args.epochs} epochs · LR = 0.001')
    ax.set_xticks(args.directions)
    ax.grid(axis='y', alpha=.2)
    ax.legend(ncol=2)
    fig.text(.5, .015, '60,000 train / 10,000 test · FF: majority vote; BP: output · fixed epochs, not equal compute',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['MNIST', 'FashionMNIST'], default='FashionMNIST')
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(5)))
    parser.add_argument('--directions', type=int, nargs='+', default=list(range(1, 11)))
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    if min(args.directions) < 1 or args.epochs < 1 or min(args.seeds) < 0 or args.num_workers < 0:
        parser.error('Invalid directions, epochs, seeds or workers')
    args.directions = sorted(set(args.directions))
    args.seeds = list(dict.fromkeys(args.seeds))
    base = ROOT/'results/experiments'
    folder = 'mnist_dd_directions' if args.dataset == 'MNIST' else 'fmnist_dd_directions'
    output = base/folder/f'e{args.epochs}_{TRAINING_CODE_SHA256[:16]}'
    csv_path = output/'runs.csv'
    sources = [csv_path, *sorted(base.glob('figure4*/runs.csv')),
               *sorted((base/'ffdd_10directions').glob('*/runs.csv'))]
    jobs = list(itertools.product(['ff_dd', 'bp_dd'], args.directions, args.seeds))
    jobs += list(itertools.product(['ff_ad', 'bp_ad'], [1], args.seeds))
    records = {}
    missing = []
    for key in jobs:
        record = recover(expected(*key, args.epochs, args.dataset), sources)
        if record is None:
            missing.append(key)
        else:
            records[key] = record
    print(f'{len(records)} compatible runs reused; {len(missing)} missing.', flush=True)
    if args.status:
        return
    if missing and args.plot_only:
        raise SystemExit('Incomplete sweep; no training started.')
    output.mkdir(parents=True, exist_ok=True)
    save_rows(csv_path, list(records.values()))
    for solver, directions, seed in missing:
        print('RUN:', solver, directions, seed, flush=True)
        subprocess.run([sys.executable, str(BENCHMARKS/'train_one_classification.py'),
                        '--dataset', args.dataset, '--model', 'mlp', '--solver', solver,
                        '--width', '50', '--depth', '5', '--seed', str(seed), '--epochs', str(args.epochs),
                        '--directions', str(directions), '--device', args.device,
                        '--num-workers', str(args.num_workers), '--summary-csv', str(csv_path)], check=True)
        key = (solver, directions, seed)
        record = recover(expected(*key, args.epochs, args.dataset), [csv_path])
        if record is None:
            raise RuntimeError(f'No valid completion record: {key}')
        records[key] = record
    tag = 'p'+'_'.join(map(str,args.directions))+'_seeds'+'_'.join(map(str,args.seeds))
    destination = output/f'accuracy_vs_directions_{tag}.png'
    plot(records, args, destination)
    print(f'Plot: {destination}\nCSV: {csv_path}')


if __name__ == '__main__':
    main()
