#!/usr/bin/env python3
"""Run MLP or CNN classification and plot completed sweeps."""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

# This file has no bootstrap block: sys.path[0] is benchmarks/, which is how
# results_store resolves. core/ is a
# dotted import, so the repository root has to be on the path as well.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from results_store import read_rows, save_rows

# The MLP sweep uses the MLP implementation whose hidden ReLU was restored.
# Untagged historical results cannot establish which implementation ran.
def training_code_sha256():
    return hashlib.sha256(b''.join(
        (ROOT / name).read_bytes() for name in (
        'core/solver.py', 'core/voting.py', 'core/core.py', 'core/data_loader.py',
        'benchmarks/training_harness.py', 'benchmarks/train_one_classification.py',
        )
    )).hexdigest()


TRAINING_CODE_SHA256 = training_code_sha256()
# The paired-probe fix affects stochastic CNN forwards. The saved MLP DD
# benchmark has zero dropout and no BatchNorm, so its probes are unchanged.
DETERMINISTIC_MLP_DD_HASHES = {
    'dec92152d49ee52c446004ff0c6004a1bff887c82c37cd3e6fc09a47bc504289'
}


def require_unchanged_training_code():
    if training_code_sha256() != TRAINING_CODE_SHA256:
        raise SystemExit('Training files changed while this runner was active. '
                         'Restart the same command to reload the code fingerprint. '
                         'Completed CSV rows are retained and matching runs will be skipped.')
METHODS = ('bp_ad', 'bp_dd', 'ff_ad', 'ff_dd')
DATASETS = ('MNIST', 'FashionMNIST')


# These exact revisions are equivalent for classification training.
# Per-record settings still must match; 50k runs cannot fill 60k configurations.
COMPATIBLE_HASHES = {'dec92152d49ee52c446004ff0c6004a1bff887c82c37cd3e6fc09a47bc504289': ('2f65f25a4fe018a1ad14fc3a49a7da683ba227629274cd61edfc3f4c0ef2d68b', 'b497ace74caabd0150406210617917fe4bda12b137d26bcc32d660e8fbe30353', '16c845c7677f43197977f52cc0e16de685a3469091e77e57cb822c4b8dca043b', 'ddd36a50dfe76dff79bb3fcc9e4fa23a4bad2970b673065f3522540982c2ae33', 'a7495291f1092d073cb07f9f81e0176e3446c24e0bdb6a6d3ec15bcb57fe5503')}


def compatible_training_hash(saved):
    return saved == TRAINING_CODE_SHA256 or saved in COMPATIBLE_HASHES.get(TRAINING_CODE_SHA256, ())


CNN_CHANNELS = {'MNIST': range(4, 33, 4), 'FashionMNIST': range(8, 57, 8)}


def keys_for(model):
    if model == 'mlp':
        return tuple((d, 'mlp', s, w, depth, seed) for d in DATASETS
                     for w in (10, 50, 100) for s in METHODS for depth in range(1, 9) for seed in range(5))
    if model == 'cnn':
        return tuple((d, 'cnn', s, w, 2, seed) for d, widths in CNN_CHANNELS.items()
                     for s in METHODS for w in widths for seed in range(5))
    raise ValueError('Expected mlp or cnn')


def valid_key(row, model, epochs=100, train_size=60000):
    try:
        key = tuple(row[k] for k in ('dataset', 'model', 'solver', 'width', 'depth', 'seed'))
        settings = dict(epochs=epochs, batch_size=256, learning_rate=0.001,
                        dd_epsilon=0.001, dd_directions=1, train_size=train_size,
                        test_size=10000, paper_legacy=True)
        if key not in keys_for(model) or any(row.get(k) != v for k, v in settings.items()):
            return None
        if row['solver'].startswith('ff_') and row.get('training_code_sha256') != TRAINING_CODE_SHA256:
            return None
        # DD probe semantics changed: earlier DD rows are not compatible.
        deterministic_mlp_dd = (model == 'mlp' and row['solver'].endswith('_dd')
                                and row.get('training_code_sha256') in DETERMINISTIC_MLP_DD_HASHES)
        if (row['solver'].endswith('_dd')
                and row.get('training_code_sha256') != TRAINING_CODE_SHA256
                and not deterministic_mlp_dd):
            return None
        if (model == 'mlp' and not deterministic_mlp_dd
                and not compatible_training_hash(row.get('training_code_sha256'))):
            return None
        value = float(row['test_accuracy_percent'])
        if not math.isfinite(value) or not 0 <= value <= 100:
            return None
        if row.get('status', 'complete') != 'complete' or row.get('completed_epochs', epochs) != epochs:
            return None
        return key
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def read_records(paths, model, epochs=100, train_size=60000):
    records = {}
    for path in paths:
        if not path.exists():
            continue
        for row in read_rows(path):
            key = valid_key(row, model, epochs, train_size)
            if key is not None:
                records[key] = row
                
    return records


def save_records(path, records):
    save_rows(path, [records[k] for k in sorted(records)])


def completion_diagnostic(target, key, model, epochs, train_size):
    rows = [r for r in read_rows(target) if tuple(r.get(k) for k in
            ('dataset', 'model', 'solver', 'width', 'depth', 'seed')) == key]
    if not rows:
        return 'No readable CSV row for this run; check the CSV header and last row.'
    row = rows[-1]
    expected = dict(epochs=epochs, batch_size=256, learning_rate=0.001,
                    dd_epsilon=0.001, dd_directions=1, train_size=train_size,
                    test_size=10000, paper_legacy=True)
    problems = [f'{name}: saved={row.get(name)!r}, expected={value!r}'
                for name, value in expected.items() if row.get(name) != value]
    for name, value in (('status', 'complete'), ('completed_epochs', epochs)):
        if row.get(name, value) != value:
            problems.append(f'{name}: saved={row.get(name)!r}, expected={value!r}')
    if model == 'mlp' and not compatible_training_hash(row.get('training_code_sha256')):
        problems.append(f"Code hash: saved={row.get('training_code_sha256')!r}, "
                        f'runner={TRAINING_CODE_SHA256!r}')
        if row.get('training_code_sha256') == training_code_sha256():
            problems.append('This result matches current files. Restart the same command '
                            'to replace the runner\'s stale in-memory hash.')
    try:
        score = float(row['test_accuracy_percent'])
        if not math.isfinite(score) or not 0 <= score <= 100:
            raise ValueError()
    except (KeyError, ValueError, TypeError):
        problems.append(f"Invalid accuracy: {row.get('test_accuracy_percent')!r}")
    return '\n'.join(problems) or 'Inspect the CSV row and requested configuration.'


def report(records, model, keys=None):
    keys = keys_for(model) if keys is None else keys
    print(f'{model.upper()}: {len(records)}/{len(keys)} completed compatible runs', flush=True)
    for dataset in DATASETS:
        for width in ((10, 50, 100) if model == 'mlp' else (None,)):
            selected = [k for k in keys if k[0] == dataset and (width is None or k[3] == width)]
            if not selected:
                continue
            label = dataset + (f' width={width}' if width else '')
            print(f'  {label}: {sum(k in records for k in selected)}/{len(selected)}', flush=True)


def recover_logs(model, epochs, train_size):
    from train_one_classification import recover_completed_log
    records = {}
    paths = {p for root in (ROOT / 'results',)
             for p in root.glob(f'log-*-classification-{model}-*/log.txt')}
    for path in sorted(paths, key=lambda p: (p.stat().st_mtime_ns, str(p))):
        row = recover_completed_log(path)
        key = valid_key(row, model, epochs, train_size)
        if key is not None:
            records[key] = row
    return records


def run_model(args, model):
    widths = (getattr(args, 'widths', None) or [50]) if model == 'mlp' else None
    seeds = sorted(set(args.seeds))
    datasets = tuple(d for d in DATASETS if d in args.datasets)
    keys = tuple(k for k in keys_for(model) if k[0] in datasets and k[-1] in seeds and (widths is None or k[3] in widths))
    seed_tag = '5seeds' if seeds == list(range(5)) else 'seeds' + '-'.join(map(str, seeds))
    # Keep historical paths for cached CSVs and downstream baseline scripts.
    prefix = {'mlp': 'figure4', 'cnn': 'figure5'}[model]
    output = args.output_root.resolve() / f'{prefix}_{seed_tag}_e{args.epochs}_n{args.train_size}'
    output = output.with_name(output.name + '_last_vote')
    if widths is not None:
        output = output.with_name(output.name + '_w' + '-'.join(map(str, sorted(set(widths)))))
    if datasets != DATASETS:
        output = output.with_name(output.name + '_' + '-'.join(datasets))
    target = output / 'runs.csv'
    sources = sorted({p for base in (ROOT / 'results/experiments', args.output_root)
                      for pattern in ('runs.jsonl', 'runs.csv') for p in base.rglob(pattern) if p.resolve() != target},
                     key=lambda p: (p.stat().st_mtime_ns, str(p))) + [target]
    if args.status:
        records = recover_logs(model, args.epochs, args.train_size)
        records.update(read_records(sources, model, args.epochs, args.train_size))
        records = {k: r for k, r in records.items() if k in keys}
        report(records, model, keys)
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.runner.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f'Another runner is using {output}')
        records = recover_logs(model, args.epochs, args.train_size)
        recovered = len(records)
        records.update(read_records(sources, model, args.epochs, args.train_size))
        records = {k: r for k, r in records.items() if k in keys}
        print(f'Found {recovered} compatible completed logs', flush=True)
        save_records(target, records)
        records = {k: r for k, r in records.items() if k in keys}
        report(records, model, keys)
        print(f'Automatic CSV resume: {len(records)} complete; {len(keys) - len(records)} remaining.', flush=True)
        print(f'Results: {target}', flush=True)
        for key in keys:
            # Recheck persisted completions immediately before launching training.
            records = {k: r for k, r in read_records([target], model, args.epochs, args.train_size).items() if k in keys}
            if key in records:
                print('SKIP:', *key, flush=True)
                continue
            dataset, _, solver, width, depth, seed = key
            require_unchanged_training_code()
            print('RUN:', *key, flush=True)
            subprocess.run([sys.executable, str(ROOT / 'benchmarks/train_one_classification.py'),
                            '--dataset', dataset, '--model', model, '--solver', solver,
                            '--width', str(width), '--depth', str(depth), '--seed', str(seed),
                            '--epochs', str(args.epochs), '--batch-size', '256', '--learning-rate', '0.001',
                            '--epsilon', '0.001', '--directions', '1', '--train-size', str(args.train_size),
                            '--device', args.device, '--num-workers', str(args.num_workers),
                            '--summary-csv', str(target)], cwd=ROOT, check=True)
            require_unchanged_training_code()
            records = {k: r for k, r in read_records([target], model, args.epochs, args.train_size).items() if k in keys}
            if key not in records:
                detail = completion_diagnostic(target, key, model, args.epochs, args.train_size)
                raise SystemExit(f'Run returned without a valid completion record: {key}.\n'
                                 f'{detail}\nCSV retained at {target}. Plot withheld.')
        if set(records) != set(keys):
            raise SystemExit('Incomplete sweep; plot withheld.')
        save_records(target, records)
        for dataset in (datasets if widths is not None else (None,)):
            plot_name = f'{model}_{dataset}.png' if dataset else f'{model}.png'
            extra = (['--widths', *map(str, widths), '--datasets', dataset]
                     if dataset else ['--datasets', *datasets])
            # Deferred: a sweep that only trains must not require matplotlib,
            # as it did not when this plot was a subprocess outside the repo.
            from core.plotting import classification_main
            classification_main([str(target),
                                 '--model', model, '--epochs', str(args.epochs), '--train-size', str(args.train_size),
                                 '--output', str(output / plot_name), '--seeds', *map(str, seeds)] + extra)
            print(f'Complete: {output / plot_name}')



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('mlp', 'cnn', 'all'), default='all')
    parser.add_argument('--widths', nargs='+', type=int, choices=(10, 50, 100),
                        help='MLP only: hidden widths (default: 50); save separate dataset plots')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--seeds', nargs='+', type=int, choices=range(5), default=list(range(5)))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--train-size', type=int, choices=(60000,), default=60000)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--output-root', type=Path, default=ROOT / 'results/experiments')
    parser.add_argument('--status', action='store_true', help='Read-only check; no training or plotting')
    args = parser.parse_args()
    if args.widths is not None and args.model != 'mlp':
        parser.error('--widths requires --model mlp')
    if args.epochs <= 0:
        parser.error('--epochs must be positive')
    for model in (('mlp', 'cnn') if args.model == 'all' else (args.model,)):
        run_model(args, model)


if __name__ == '__main__':
    main()
