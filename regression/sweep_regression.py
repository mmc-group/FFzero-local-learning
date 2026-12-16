#!/usr/bin/env python3
"""Run synthetic and MNIST regression tasks and plot completed sweeps."""
# sibling experiment folders on sys.path, so this script also runs directly
import sys as _sys, pathlib as _pathlib
_R = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_R)] + [str(_R / _f) for _f in (
    'core', 'benchmarks', 'mlp', 'cnn', 'regression',
    'comparison', 'extensions', 'onn', 'figures')]
import argparse
import ast
import fcntl
import hashlib
import json
import math
import re
from pathlib import Path
import subprocess
import sys
from results_store import read_rows, save_rows

ROOT = Path(__file__).resolve().parents[1]
# Historical MNIST summaries do not identify the solver revision. Never reuse
# them as evidence for corrected MNIST runs.
def training_code_sha256():
    return hashlib.sha256(b''.join(
        (ROOT / name).read_bytes() for name in (
        'core/solver.py', 'core/core.py', 'core/data_loader.py',
        'benchmarks/training_harness.py', 'regression/train_one_regression.py',
        )
    )).hexdigest()


TRAINING_CODE_SHA256 = training_code_sha256()


def require_unchanged_training_code():
    if training_code_sha256() != TRAINING_CODE_SHA256:
        raise SystemExit('Training files changed while this runner was active. '
                         'Restart the same command to reload the current code fingerprint. '
                         'Saved results are retained; compatible completed runs will be skipped.')
TASKS = {
    'function1': ('function1', 'mlp', range(10, 101, 10)),
    'function2': ('function2', 'mlp', range(20, 201, 20)),
    'mnist-mlp': ('MNIST', 'mlp', range(10, 101, 10)),
    'mnist-cnn': ('MNIST', 'cnn', range(4, 33, 4)),
}
PAPER_TASKS = ('function1', 'function2', 'mnist-cnn')


def add_task_arguments(parser):
    parser.add_argument('--tasks', nargs='+', choices=tuple(TASKS), default=PAPER_TASKS,
                        help='Default: ' + ' '.join(PAPER_TASKS))
    parser.add_argument('--reuse-tasks', nargs='+', choices=PAPER_TASKS, default=[],
                        help='Allow compatible historical records for unchanged tasks.')


METHODS = ('bp_ad', 'bp_dd', 'ff_ad', 'ff_dd')
KEYS = tuple((d, m, s, w, seed) for d, m, widths in TASKS.values()
             for s in METHODS for w in widths for seed in range(5))


# Previous revisions are reusable only for configurations unaffected by the BN restoration.
# Per-record settings still must match; 50k runs cannot fill 60k configurations.
COMPATIBLE_HASHES = {'ce8945a63dc7bb7461076f8c4070f77bf09e3002532ea08d2aad133cce8f4bac': ('52d12ccd928526469290c8c7395a13773c2aeae5155acdd74c5d8a41260cc2ed', 'c4a4ffb69e77e1406cb7454daae88e69e6ba8825f74b5b51862212ab2aeb5eac', '6c13696223b37c9bb0a38f6e5c4c66a0be667523a14f13d8ec1edd47a5dd4e3c', 'b1a99f5da2ad736729d1424dbb436b624b6ef2742048a64a3ae484121d368fa1')}
ORIGINAL_INITIALIZATION_HASHES = {'ce8945a63dc7bb7461076f8c4070f77bf09e3002532ea08d2aad133cce8f4bac': 'df59dadff8f35d6a4a2ebd63438795a28923aeb55b1ac99d43184deb9a065e99'}


def compatible_training_hash(saved, row=None):
    # The classification tie-break change in solver.py does not affect regression.
    if (TRAINING_CODE_SHA256 == '5bc5cf35d2f828430cb8cb03d2aaa59939d8f24a8031ed766b6c9e2b0ba901f8'
            and saved == 'e4c52da2ac69ced424667a304a6cf31a7d2d79f0e7988e226cae27196b904755'):
        return True
    if saved == TRAINING_CODE_SHA256:
        return True
    if (row is not None and row.get('initialization', 'original') == 'original'
            and saved == ORIGINAL_INITIALIZATION_HASHES.get(TRAINING_CODE_SHA256)):
        return True
    # Only MNIST CNN BP changed: old evaluation-mode BN results must be rerun.
    affected = row is None or (row.get('dataset') == 'MNIST'
        and row.get('model') == 'cnn' and row.get('solver') in ('bp_ad', 'bp_dd'))
    return not affected and saved in COMPATIBLE_HASHES.get(TRAINING_CODE_SHA256, ())


def selected_keys(tasks=PAPER_TASKS, seeds=range(5), methods=METHODS):
    selected = {TASKS[name][:2] for name in tasks}
    return tuple(k for k in KEYS if k[:2] in selected and k[-1] in seeds and k[2] in methods)


def valid_key(row, epochs=100, mnist_train_size=60000, allow_legacy_mnist=False, learning_rate=0.001, reuse_tasks=(), initialization='original', init_std=0.01):
    """Legacy summaries are emitted after training returns; new ones also attest epochs."""
    try:
        key = tuple(row[k] for k in ('dataset', 'model', 'solver', 'width', 'seed'))
        expected = dict(depth=2, epochs=epochs, batch_size=256, learning_rate=learning_rate,
                        dd_epsilon=0.001, dd_directions=1, paper_legacy=True,
                        train_size=10000 if key[0].startswith('function') else mnist_train_size,
                        test_size=2000 if key[0].startswith('function') else 10000)
        if key not in KEYS or any(row.get(k) != v for k, v in expected.items()):
            return None
        if row.get('initialization', 'original') != initialization:
            return None
        if initialization == 'gaussian' and (row.get('init_std') != init_std
                or row.get('training_code_sha256') != TRAINING_CODE_SHA256):
            return None
        task = next(name for name, spec in TASKS.items() if spec[:2] == key[:2])
        if (key[0] == 'MNIST' and not allow_legacy_mnist
                and (task not in reuse_tasks or (key[1] == 'cnn' and key[2] in ('bp_ad', 'bp_dd')))
                and not compatible_training_hash(row.get('training_code_sha256'), row)):
            return None
        if not math.isfinite(float(row['test_r2'])):
            return None
        if row.get('completed_epochs', epochs) != epochs or row.get('status', 'complete') != 'complete':
            return None
        return key
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def read_records(paths, epochs=100, mnist_train_size=60000, allow_legacy_mnist=False, learning_rate=0.001, reuse_tasks=(), initialization='original', init_std=0.01):
    records = {}
    for path in paths:
        if not path.exists():
            continue
        for row in read_rows(path):
            key = valid_key(row, epochs, mnist_train_size, allow_legacy_mnist, learning_rate, reuse_tasks, initialization, init_std)
            if key is not None:
                records[key] = row
    return records


def save_records(path, records):
    save_rows(path, [records[k] for k in sorted(records)])


def completion_diagnostic(target, key, epochs, train_size, learning_rate, initialization='original', init_std=0.01):
    """Explain rejection without changing a run's recorded settings/provenance."""
    matches = []
    for row in read_rows(target):
        if tuple(row.get(k) for k in ('dataset', 'model', 'solver', 'width', 'seed')) == key:
            matches.append(row)
    if not matches:
        return f'No CSV record for this configuration in {target}.'
    row = matches[-1]
    expected = dict(depth=2, epochs=epochs, batch_size=256, learning_rate=learning_rate,
                    dd_epsilon=0.001, dd_directions=1, paper_legacy=True,
                    train_size=10000 if key[0].startswith('function') else train_size,
                    test_size=2000 if key[0].startswith('function') else 10000)
    problems = [f'{name}: saved={row.get(name)!r}, expected={value!r}'
                for name, value in expected.items() if row.get(name) != value]
    if row.get('initialization', 'original') != initialization:
        problems.append(f"initialization: saved={row.get('initialization', 'original')!r}, expected={initialization!r}")
    if initialization == 'gaussian' and row.get('init_std') != init_std:
        problems.append(f"init_std: saved={row.get('init_std')!r}, expected={init_std!r}")
    if key[0] == 'MNIST' and not compatible_training_hash(row.get('training_code_sha256'), row):
        problems.append(f"training_code_sha256: saved={row.get('training_code_sha256')!r}, "
                        f'runner={TRAINING_CODE_SHA256!r}')
        disk_hash = training_code_sha256()
        if row.get('training_code_sha256') == disk_hash:
            problems.append('Saved run matches the code currently on disk. Restart the same '
                            'command: this runner has an outdated in-memory fingerprint.')
    for name, value in (('status', 'complete'), ('completed_epochs', epochs)):
        if row.get(name, value) != value:
            problems.append(f'{name}: saved={row.get(name)!r}, expected={value!r}')
    try:
        finite = math.isfinite(float(row['test_r2']))
    except (KeyError, TypeError, ValueError):
        finite = False
    if not finite:
        problems.append(f"test_r2 is missing or non-finite: {row.get('test_r2')!r}")
    if 'training_code_sha256' not in row:
        problems.append(f"Legacy completion could not be verified from {row.get('result_dir')!r}/log.txt")
    return '\n'.join(problems) or 'Record rejected; inspect the saved JSON and runner version.'


def loader_options(script, dataset, train_size, cache_data):
    """Keep the original 60k loader usable with older single-run scripts."""
    tree = ast.parse(script.read_text())
    flags = {arg.value for node in ast.walk(tree)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and node.func.attr == 'add_argument'
             for arg in node.args if isinstance(arg, ast.Constant)
             and isinstance(arg.value, str)}
    options = []
    if '--mnist-train-size' in flags:
        options += ['--mnist-train-size', str(train_size)]
    elif dataset == 'MNIST' and train_size != 60000:
        raise SystemExit('This single-run script uses the original full MNIST loader. '
                         'Use --mnist-train-size 60000.')
    if cache_data and dataset == 'MNIST':
        if '--cache-data' in flags:
            options.append('--cache-data')
        else:
            print('Using the original data loader; this single-run script has no RAM cache.', flush=True)
    return options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--initialization', choices=('original', 'gaussian'), default='original')
    parser.add_argument('--init-std', type=float, default=0.01)
    parser.add_argument('--solvers', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--mnist-train-size', type=int, choices=(60000,), default=60000)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--output-dir', type=Path)
    add_task_arguments(parser)
    parser.add_argument('--seeds', nargs='+', type=int, choices=range(5), default=list(range(5)))
    parser.add_argument('--cache-data', action='store_true')
    parser.add_argument('--status', action='store_true', help='Read-only coverage check; no training or plotting')
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error('--epochs must be positive')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('--learning-rate must be finite and positive')
    if not math.isfinite(args.init_std) or args.init_std <= 0:
        parser.error('--init-std must be finite and positive')
    methods = tuple(m for m in METHODS if m in args.solvers)
    tasks = tuple(name for name in TASKS if name in args.tasks)
    keys = selected_keys(tasks, args.seeds, methods)
    seed_tag = '5seeds' if set(args.seeds) == set(range(5)) else 'seeds' + '-'.join(map(str, sorted(set(args.seeds))))
    variant = (f'_lr{args.learning_rate:g}' if args.learning_rate != 0.001 else '')
    if methods != METHODS:
        variant += '_' + '-'.join(methods)
    if args.initialization != 'original':
        variant += f'_init{args.initialization}_std{args.init_std:g}'
    output = (args.output_dir or ROOT / 'results/experiments' /
              f"regression_{'_'.join(tasks)}_{seed_tag}_e{args.epochs}_n{args.mnist_train_size}_corrected{variant}").resolve()
    target = output / 'runs.csv'
    sources = sorted({p for base in (ROOT / 'results/experiments',)
                      for pattern in ('runs.jsonl', 'runs.csv') for p in base.rglob(pattern) if p != target},
                     key=lambda p: (p.stat().st_mtime_ns, str(p))) + [target]
    if args.status:
        records = {k: r for k, r in read_records(sources, args.epochs, args.mnist_train_size, learning_rate=args.learning_rate, reuse_tasks=args.reuse_tasks, initialization=args.initialization, init_std=args.init_std).items() if k in keys}
        report(records, keys)
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.runner.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another regression runner is using this output directory.')
        records = {k: r for k, r in read_records(sources, args.epochs, args.mnist_train_size, learning_rate=args.learning_rate, reuse_tasks=args.reuse_tasks, initialization=args.initialization, init_std=args.init_std).items() if k in keys}
        save_records(target, records)
        report(records, keys)
        print(f'Automatic CSV resume: {len(records)} complete; {len(keys) - len(records)} remaining.', flush=True)
        print(f'Results: {target}', flush=True)
        for key in keys:
            # Recheck persisted completions immediately before launching training.
            records = {k: r for k, r in read_records([target], args.epochs, args.mnist_train_size, learning_rate=args.learning_rate, reuse_tasks=args.reuse_tasks, initialization=args.initialization, init_std=args.init_std).items() if k in keys}
            if key in records:
                print('SKIP:', *key, flush=True)
                continue
            dataset, model, solver, width, seed = key
            script = ROOT / 'regression/train_one_regression.py'
            extra_options = loader_options(script, dataset, args.mnist_train_size, args.cache_data)
            require_unchanged_training_code()
            print('RUN:', *key, flush=True)
            subprocess.run([sys.executable, str(script),
                            '--dataset', dataset, '--model', model, '--solver', solver,
                            '--width', str(width), '--depth', '2', '--seed', str(seed),
                            '--epochs', str(args.epochs), '--batch-size', '256', '--learning-rate', str(args.learning_rate),
                            '--epsilon', '0.001', '--directions', '1', '--device', args.device,
                            '--num-workers', str(args.num_workers),
                            '--initialization', args.initialization, '--init-std', str(args.init_std),
                            '--summary-csv', str(target)]
                           + extra_options, cwd=ROOT, check=True)
            require_unchanged_training_code()
            records = {k: r for k, r in read_records([target], args.epochs, args.mnist_train_size, learning_rate=args.learning_rate, reuse_tasks=args.reuse_tasks, initialization=args.initialization, init_std=args.init_std).items() if k in keys}
            if key not in records:
                detail = completion_diagnostic(target, key, args.epochs,
                                               args.mnist_train_size, args.learning_rate, args.initialization, args.init_std)
                raise SystemExit(f'Run returned without a valid completion record: {key}.\n'
                                 f'{detail}\nSaved record retained at {target}. Plot withheld.')
            print(f'Completed {len(records)}/{len(keys)}', flush=True)
        if set(records) != set(keys):
            raise SystemExit('Incomplete sweep; plot withheld.')
        save_records(target, records)
        # Deferred: a sweep that only trains must not require matplotlib,
        # as it did not when this figure was a subprocess outside the repo.
        from core.plotting import regression_main
        regression_main([str(target),
                         '--epochs', str(args.epochs), '--mnist-train-size', str(args.mnist_train_size),
                         '--tasks', *tasks, '--seeds', *map(str, args.seeds),
                         '--learning-rate', str(args.learning_rate), '--solvers', *methods,
                         '--output', str(output / 'regression.png'),
                         '--initialization', args.initialization, '--init-std', str(args.init_std)]
                        + (['--clip-negative-r2', '--plot-style', 'boxplot'] if tasks == PAPER_TASKS else [])
                        + (['--reuse-tasks', *args.reuse_tasks] if args.reuse_tasks else []))
        print(f'Complete: {output / "regression.png"}')


def report(records, keys=KEYS):
    print(f'Completed compatible runs: {len(records)}/{len(keys)}', flush=True)
    for d, m, widths in TASKS.values():
        count = sum(k[:2] == (d, m) for k in keys)
        if count:
            print(f'  {d} {m}: {sum(k[:2] == (d, m) for k in records)}/{count}', flush=True)


if __name__ == '__main__':
    main()
