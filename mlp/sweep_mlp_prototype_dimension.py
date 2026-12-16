#!/usr/bin/env python3
"""MNIST MLP prototype dimensions with frozen linear projections."""
# sibling experiment folders on sys.path, so this script also runs directly
import sys as _sys, pathlib as _pathlib
_R = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_R)] + [str(_R / _f) for _f in (
    'core', 'benchmarks', 'mlp', 'cnn', 'regression',
    'comparison', 'extensions', 'onn', 'figures')]
import argparse
import csv
import hashlib
import logging
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BENCHMARKS = ROOT / 'benchmarks'
sys.path.insert(0, str(ROOT))


def fingerprint():
    import ast
    digest = hashlib.sha256()
    for path in [Path(__file__), BENCHMARKS / 'training_harness.py', BENCHMARKS / 'train_one_classification.py',
                 ROOT / 'core/solver.py', ROOT / 'core/core.py', ROOT / 'core/data_loader.py']:
        if path == Path(__file__):
            source = path.read_text()
            for node in ast.parse(source).body:
                if isinstance(node, ast.FunctionDef) and node.name not in ('plot', 'fingerprint'):
                    digest.update(ast.get_source_segment(source, node).encode())
        else:
            digest.update(path.read_bytes())
    value = digest.hexdigest()[:16]
    return value


# CLI name -> value stored in the checkpoint and the CSV.
PROJECTIONS = {'linear-default': 'linear_default'}
OUTPUT_DIRS = {'linear-default': 'mnist_reference_dimension_linear'}


def projected_model(options, dimension, projection):
    if projection != 'linear-default':
        raise ValueError(f'Unsupported projection: {projection}')
    import numpy as np
    import torch
    import torch.nn.functional as F
    from core.solver import mlp_model, mlp_layer

    class ProjectedLayer(mlp_layer):
        def logits_from_output(self, z):
            z = z @ self.reference_projection.T
            z = z / z.norm(p=2, dim=1, keepdim=True)
            return z @ self.ref.T.float()

        def multi_class_margin_loss(self, z, y_train, margin=0.3):
            sim = self.logits_from_output(z)
            true_sim = sim[torch.arange(len(y_train), device=y_train.device), y_train]
            return F.relu(margin + sim - true_sim.unsqueeze(1)).sum()

    # Original model initialization and feature propagation are untouched.
    model = mlp_model(options)
    for i, layer in enumerate(model.layers[:-1]):
        # Isolate projection initialization from model weights and training RNG.
        projection_seed = int(np.random.SeedSequence(
            [options['seed'], i, 9183]).generate_state(1, dtype=np.uint64)[0])
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(projection_seed)
            linear = torch.nn.Linear(50, dimension, bias=False,
                                     device='cpu', dtype=torch.float32)
            matrix = linear.weight.detach().numpy().copy()
        ref_rng = np.random.default_rng(np.random.SeedSequence([options['seed'], i, dimension, 4291]))
        rotation, _ = np.linalg.qr(ref_rng.normal(size=(dimension, dimension)))
        simplex = np.zeros((10, dimension))
        simplex[:, :10] = np.eye(10) - np.ones((10, 10)) / 10
        simplex /= np.linalg.norm(simplex, axis=1, keepdims=True)
        refs = simplex @ rotation
        layer.__class__ = ProjectedLayer
        layer.register_buffer('reference_projection', torch.tensor(matrix, dtype=torch.float32,
                                                                   device=options['device']))
        layer.ref = torch.tensor(refs, dtype=torch.float64, device=options['device'])
    return model


def load_model(path, device='cpu'):
    """Return a restored model; use layer.ref_logits(x) for the projected FF classifier."""
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    options = dict(checkpoint['options'], device=device, logger=logging.getLogger('restored_model'))
    options['ref'] = {f'layer_{i}': ref.to(device) for i, ref in enumerate(checkpoint['references'])}
    if checkpoint.get('projection_type') != 'linear_default':
        raise ValueError('Expected a linear-default checkpoint')
    model = projected_model(options, checkpoint['reference_dimension'], 'linear-default')
    model.load_state_dict(checkpoint['state_dict'])
    for layer, ref in zip(model.layers, checkpoint['references']):
        layer.ref = ref.to(device)
    model.eval()
    return model


def train(args, dimension, seed, path, code):
    import torch
    import training_harness
    from train_one_classification import build_options
    options = build_options(argparse.Namespace(
        dataset='MNIST', model='mlp', width=50, depth=5, seed=seed, epochs=args.epochs,
        batch_size=256, learning_rate=0.001, epsilon=0.001, directions=1,
        train_size=60000, solver='ff_ad', device=args.device, num_workers=args.num_workers))
    options['save_artifacts'] = False
    saved = {}
    original = training_harness.solver

    def solver(train_loader, test_loader, opt):
        model = projected_model(opt, dimension, args.projection)
        histories = model.train_all_layers(train_loader, test_loader)
        saved['state_dict'] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        saved['references'] = [layer.ref.detach().cpu().clone() for layer in model.layers]
        saved['options'] = {k: (sorted(v) if isinstance(v, set) else v)
                            for k, v in opt.items() if k not in ('ref', 'logger')}
        saved['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return (model, *histories)

    training_harness.solver = solver
    try:
        result = training_harness.main(options)
    finally:
        training_harness.solver = original
    history = result['test_accuracy_all'][0]
    if len(history) != 6 or any(len(values) != args.epochs for values in history.values()):
        raise RuntimeError('Incomplete training; checkpoint not saved')
    accuracy = [float(history[f'layer_{i}'][-1]) for i in range(6)]
    vote = float(result['final_vote_accuracy_all'][0])
    import math
    if not all(math.isfinite(v) and 0 <= v <= 100 for v in accuracy + [vote]):
        raise RuntimeError('Invalid accuracy; checkpoint not saved')
    if fingerprint() != code:
        raise RuntimeError('Code changed during training; restart the command')
    saved.update(projection_type=PROJECTIONS[args.projection], reference_dimension=dimension,
                 seed=seed, epochs=args.epochs,
                 fingerprint=code, layer_accuracy=accuracy, vote_accuracy=vote,
                 train_size=60000, test_size=10000, status='complete')
    temporary = path.with_suffix('.tmp.pt')
    torch.save(saved, temporary)
    temporary.replace(path)
    return saved


def write_csv(path, records):
    rows = []
    for record in records:
        row = {k: record[k] for k in ('reference_dimension', 'seed', 'epochs', 'fingerprint',
                                      'trainable_parameters', 'train_size', 'test_size', 'vote_accuracy')}
        row = {'projection_type': record['projection_type'], **row}
        row.update({f'layer_{i+1}_accuracy': value for i, value in enumerate(record['layer_accuracy'])})
        rows.append(row)
    temporary = path.with_suffix('.tmp.csv')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def plot(records, args, destination):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(19.5, 15))
    grid = fig.add_gridspec(3, 3)
    axes = [fig.add_subplot(grid[row, col]) for row in range(2) for col in range(3)]
    axes.append(fig.add_subplot(grid[2, 1]))
    for index, ax in enumerate(axes):
        values = [[r['vote_accuracy'] if index == 6 else r['layer_accuracy'][index]
                   for r in records if r['reference_dimension'] == d] for d in args.dims]
        ax.boxplot(values, positions=args.dims, widths=2.5, showfliers=False, manage_ticks=False,
                   patch_artist=True, boxprops=dict(facecolor='tab:orange', edgecolor='tab:orange', alpha=0.2),
                   medianprops=dict(color='tab:orange'), whiskerprops=dict(color='tab:orange'),
                   capprops=dict(color='tab:orange'))
        ax.plot(args.dims, [np.median(samples) for samples in values],
                color='tab:orange', marker='o', linestyle='-', linewidth=1.8, markersize=4,
                label='Median across seeds', zorder=4)
        for d, samples in zip(args.dims, values):
            ax.scatter([d] * len(samples), samples, s=12, color='tab:orange', alpha=0.6)
        ax.set_title('Majority vote' if index == 6 else 'Output layer' if index == 5 else f'Hidden layer {index+1}',
                     fontsize=19, fontweight='normal')
        ax.axvspan(47, 53, color='#0072B2', alpha=0.10, zorder=0)
        ax.axvline(50, color='#0072B2', linestyle='--', linewidth=1.2, zorder=1)
        ax.text(50, .98, 'Experiment dimension: 50', transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=14, color='#0072B2',
                bbox=dict(facecolor='white', edgecolor='none', alpha=.85))
        ax.set_xticks(args.dims)
        ax.tick_params(axis='both', labelsize=14)
        for tick, dimension in zip(ax.get_xticklabels(), args.dims):
            if dimension == 50:
                tick.set_color('#0072B2')
                tick.set_fontweight('bold')
        ax.margins(y=.18)
        ax.set_xlabel('Hidden prototype dimension', fontsize=17)
        ax.set_ylabel('Test accuracy (%)', fontsize=17)
        ax.grid(axis='y', alpha=0.2)
    fig.tight_layout()
    fig.savefig(destination, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dims', nargs='+', type=int, default=list(range(10, 101, 10)))
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--projection', choices=sorted(PROJECTIONS), default='linear-default',
                        help='reference projection initialization; the paper uses linear-default')
    parser.add_argument('--output-dir', type=Path, default=None,
                        help='defaults to the directory of the selected projection arm')
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = ROOT / 'results/experiments' / OUTPUT_DIRS[args.projection]
    if any(d not in range(10, 101, 10) for d in args.dims) or any(s < 0 for s in args.seeds):
        parser.error('Dimensions must be 10,20,...,100; seeds must be nonnegative')
    if args.epochs < 1 or args.num_workers < 0:
        parser.error('epochs must be positive and num-workers nonnegative')
    args.dims = sorted(set(args.dims))
    args.seeds = list(dict.fromkeys(args.seeds))
    code = fingerprint()
    output = args.output_dir / f'e{args.epochs}_{code}'
    output.mkdir(parents=True, exist_ok=True)
    import torch
    records = []
    for dimension in args.dims:
        for seed in args.seeds:
            path = output / f'model_dim{dimension}_seed{seed}.pt'
            if path.exists():
                record = torch.load(path, map_location='cpu', weights_only=True)
                if (record.get('fingerprint') != code or record.get('status') != 'complete'
                        or record.get('projection_type') != PROJECTIONS[args.projection]
                        or record.get('seed') != seed or record.get('reference_dimension') != dimension):
                    raise ValueError(f'Incompatible checkpoint: {path}')
                print(f'SKIP: {path}', flush=True)
            elif args.plot_only:
                raise FileNotFoundError(f'Missing checkpoint: {path}; no training started')
            else:
                print(f'RUN: reference dimension={dimension}, seed={seed}', flush=True)
                record = train(args, dimension, seed, path, code)
            records.append({k: v for k, v in record.items() if k not in ('state_dict', 'references', 'options')})
            # Rebuild summary from completed checkpoints, including earlier subsets.
            all_records = [torch.load(p, map_location='cpu', weights_only=True)
                           for p in sorted(output.glob('model_dim*_seed*.pt'))]
            write_csv(output / 'runs.csv', all_records)
    tag = 'dims' + '_'.join(map(str, args.dims)) + '_seeds' + '_'.join(map(str, args.seeds))
    destination = output / f'accuracy_boxplots_{tag}.png'
    plot(records, args, destination)
    print(f'Plot: {destination}\nModels and CSV: {output}')


if __name__ == '__main__':
    main()
