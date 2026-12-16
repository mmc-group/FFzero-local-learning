#!/usr/bin/env python3
"""Download MNIST and Fashion-MNIST into datasets/, so no runner has to.

Neither results/ nor datasets/ is part of this repository: a fresh checkout
carries no data and no output, and both appear as experiments run. Every
runner creates its own output folder, and core/data_loader.py downloads what
it needs. The comparison runners are the exception: each takes --download and
defaults to off, and each names its output folder after a hash of its own
source, so turning that default around would rename the folder and orphan
every run already completed. Fetching the data once up front leaves those
files untouched and makes the flag moot.

Run before anything else, or let runs/rerun_everything.sh do it:

    python datasets/fetch_datasets.py

Already downloaded, this checks the archives and exits. Nothing is re-fetched.
With --status it reports what is on disk and downloads nothing.
"""
# sibling experiment folders on sys.path, so this script also runs directly
import sys as _sys, pathlib as _pathlib
_R = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_R)] + [str(_R / _f) for _f in (
    'core', 'benchmarks', 'mlp', 'cnn', 'regression',
    'comparison', 'extensions', 'onn')]
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETS = ('MNIST', 'FashionMNIST')
# What torchvision's own _check_exists looks for in <root>/<name>/raw: the
# extracted archives, not the folder. A download that fails part way leaves
# the folder behind, so the folder alone says nothing about the data.
FILES = ('train-images-idx3-ubyte', 'train-labels-idx1-ubyte',
         't10k-images-idx3-ubyte', 't10k-labels-idx1-ubyte')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', type=Path, default=ROOT / 'datasets',
                        help='where to put them (default: datasets/ beside this file)')
    parser.add_argument('--datasets', nargs='+', choices=SETS, default=list(SETS))
    parser.add_argument('--status', action='store_true',
                        help='report what is present and download nothing')
    args = parser.parse_args()

    if args.status:
        for name in args.datasets:
            raw = args.root / name / 'raw'
            missing = [f for f in FILES if not (raw / f).is_file()]
            state = ('present' if not missing
                     else 'absent' if len(missing) == len(FILES)
                     else f'partial ({len(missing)} of {len(FILES)} missing)')
            print(f'  {name:14s} {state}  {raw}')
        return 0

    from torchvision import datasets as torchvision_datasets
    args.root.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        builder = getattr(torchvision_datasets, name)
        for train in (True, False):
            builder(root=str(args.root), train=train, download=True)
        print(f'  {name:14s} ready  {args.root / name / "raw"}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
