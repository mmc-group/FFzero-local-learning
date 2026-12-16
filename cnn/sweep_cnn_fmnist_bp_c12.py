#!/usr/bin/env python3
"""Fashion-MNIST 12-channel CNN BP baselines: bp_ad and bp_dd, five seeds.

Figure 4 needs a width-12 Fashion-MNIST CNN, which the classification sweep
(8..56 channels) never trains, so these ten runs are their own experiment.
plot_comparison.py picks them up through its figure[45]*/runs.csv glob.
Re-entrant: a run already recorded under any figure5* folder is skipped.
"""
# sibling experiment folders on sys.path, so this script also runs directly
import sys as _sys, pathlib as _pathlib
_R = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_R)] + [str(_R / _f) for _f in (
    'core', 'benchmarks', 'mlp', 'cnn', 'regression',
    'comparison', 'extensions', 'onn', 'figures')]
import argparse
from pathlib import Path
import subprocess
import sys
from sweep_mlp_dd_direction_count import expected, recover

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BENCHMARKS = ROOT / 'benchmarks'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args()
    if min(args.seeds)<0 or args.num_workers<0:
        parser.error('Seeds and worker count must be nonnegative')
    if args.epochs<1:
        parser.error('Epochs must be positive')
    base = ROOT/'results/experiments'
    # The folder says what is in it, so a shorter run cannot be read back as
    # the paper's; at the default the name is the one the paper's runs are in.
    seeds = dict.fromkeys(args.seeds)
    tag = '5seeds' if list(seeds)==list(range(5)) else 'seeds'+'-'.join(map(str,seeds))
    output = base/f'figure5_benchmark_FashionMNIST_c12_{tag}_e{args.epochs}_paired'
    csv_path = output/'runs.csv'
    jobs=[]
    for solver in ['bp_ad','bp_dd']:
        for seed in seeds:
            config=expected(solver,1,seed,args.epochs)
            config.update(model='cnn',width=12,depth=2)
            if recover(config, sorted(base.glob('figure5*/runs.csv'))) is not None:
                print('SKIP (already complete):',solver,seed,flush=True)
            else:
                jobs.append((solver,seed,config))
    print(f'{len(jobs)} of {2*len(seeds)} runs still to train.',flush=True)
    if args.status:return
    for solver,seed,config in jobs:
        subprocess.run([sys.executable,str(BENCHMARKS/'train_one_classification.py'),
            '--dataset','FashionMNIST','--model','cnn','--solver',solver,
            '--width','12','--depth','2','--epochs',str(args.epochs),'--seed',str(seed),
            '--batch-size','256','--learning-rate','0.001','--epsilon','0.001','--directions','1',
            '--train-size','60000','--device',args.device,'--num-workers',str(args.num_workers),
            '--summary-csv',str(csv_path)],check=True)
        if recover(config,[csv_path]) is None:
            raise RuntimeError('No compatible completion record; plots withheld')
    # Training only. Figure 4 is drawn by the figure stage, so that every
    # command in the runbook does one thing a reader can follow.
    print(f'Results: {csv_path}')


if __name__=='__main__':main()
