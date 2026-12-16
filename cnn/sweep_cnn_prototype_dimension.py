#!/usr/bin/env python3
"""Fixed 12-channel MNIST CNN: prototype dimensions with frozen linear projections."""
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
    # This exact training revision predates plot-independent hashing.
    return value


def projected_model(options, dimension, projection_type, example):
    if projection_type != 'linear':
        raise ValueError(f'Unsupported projection: {projection_type}')
    import numpy as np
    import torch
    from core.solver import cnn_model
    model = cnn_model(options)
    # Build the original 10-reference model first: identical conv/FC initialization
    # and global random-state consumption for every dimension and projection kind.
    with torch.no_grad():
        model.mapping_layer(example)
    for i, layer in enumerate(model.layers[:2]):
        mappings, references = [], []
        for channel, original in enumerate(layer.mapping):
            spatial = original.in_features
            seed = int(np.random.SeedSequence([options['seed'], i, channel, 9183])
                       .generate_state(1, dtype=np.uint64)[0])
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                mapping = torch.nn.Linear(spatial, dimension, bias=False, device='cpu')
            mapping.requires_grad_(False)
            mappings.append(mapping.to(options['device']))
            rng = np.random.default_rng(np.random.SeedSequence(
                [options['seed'], i, channel, dimension, 4291]))
            rotation, _ = np.linalg.qr(rng.normal(size=(dimension, dimension)))
            simplex = np.zeros((10, dimension))
            simplex[:, :10] = np.eye(10) - np.ones((10, 10)) / 10
            simplex /= np.linalg.norm(simplex, axis=1, keepdims=True)
            references.append(torch.tensor(simplex @ rotation, dtype=torch.float64,
                                           device=options['device']))
        layer.mapping = torch.nn.ModuleList(mappings)
        layer.ref = references
    return model


def load_model(path, device='cpu'):
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    options = dict(checkpoint['options'], device=device, logger=logging.getLogger('restored_model'))
    options['ref'] = {f'layer_{i}': ([r.to(device) for r in ref] if isinstance(ref, list)
                                   else ref.to(device))
                      for i, ref in enumerate(checkpoint['references'])}
    model = projected_model(options, checkpoint['reference_dimension'], checkpoint['projection_type'],
                            torch.zeros(1, 1, 28, 28, device=device))
    model.load_state_dict(checkpoint['state_dict'])
    for i, layer in enumerate(model.layers):
        layer.ref = options['ref'][f'layer_{i}']
    model.eval()
    return model


def train(args, dimension, seed, path, code, projection_type):
    import torch
    import training_harness
    from train_one_classification import build_options
    options = build_options(argparse.Namespace(
        dataset='MNIST', model='cnn', width=12, depth=2, seed=seed, epochs=args.epochs,
        batch_size=256, learning_rate=0.001, epsilon=0.001, directions=1,
        train_size=60000, solver='ff_ad', device=args.device, num_workers=args.num_workers))
    options['save_artifacts'] = False
    saved = {}
    original = training_harness.solver

    def solver(train_loader, test_loader, opt):
        example = train_loader.dataset[0][0].unsqueeze(0).to(opt['device'])
        model = projected_model(opt, dimension, projection_type, example)
        histories = model.train_all_layers(train_loader, test_loader)
        saved['state_dict'] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        saved['references'] = [([r.detach().cpu().clone() for r in layer.ref] if isinstance(layer.ref, list)
                                else layer.ref.detach().cpu().clone()) for layer in model.layers]
        saved['options'] = {k: (sorted(v) if isinstance(v, set) else v)
                            for k, v in opt.items() if k not in ('ref', 'logger')}
        saved['optimized_parameters'] = sum(p.numel() for p in model.params_to_optimize)
        saved['projection_input_dims'] = [layer.mapping[0].in_features for layer in model.layers[:2]]
        saved['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return (model, *histories)

    training_harness.solver = solver
    try:
        result = training_harness.main(options)
    finally:
        training_harness.solver = original
    history = result['test_accuracy_all'][0]
    if len(history) != 3 or any(len(values) != args.epochs for values in history.values()):
        raise RuntimeError('Incomplete training; checkpoint not saved')
    accuracy = [float(history[f'layer_{i}'][-1]) for i in range(3)]
    vote = float(result['final_vote_accuracy_all'][0])
    import math
    if not all(math.isfinite(v) and 0 <= v <= 100 for v in accuracy + [vote]):
        raise RuntimeError('Invalid accuracy; checkpoint not saved')
    if fingerprint() != code:
        raise RuntimeError('Code changed during training; restart the command')
    saved.update(projection_type=projection_type, reference_dimension=dimension, seed=seed, epochs=args.epochs,
                 fingerprint=code, layer_accuracy=accuracy, vote_accuracy=vote,
                 train_size=60000, test_size=10000, status='complete')
    temporary = path.with_suffix('.tmp.pt')
    torch.save(saved, temporary)
    temporary.replace(path)
    return saved


def write_csv(path, records):
    rows = []
    for record in records:
        row = {k: record[k] for k in ('projection_type', 'reference_dimension', 'seed', 'epochs', 'fingerprint', 'optimized_parameters',
                                      'trainable_parameters', 'train_size', 'test_size', 'vote_accuracy')}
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
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    names = ['Convolutional layer 1', 'Convolutional layer 2', 'Output layer', 'Majority vote']
    for index, ax in enumerate(axes.flat):
        for kind, color in [('linear', 'tab:orange')]:
            if kind not in args.projections:
                continue
            values = [[r['vote_accuracy'] if index == 3 else r['layer_accuracy'][index]
                       for r in records if r['reference_dimension'] == d and r['projection_type'] == kind]
                      for d in args.dims]
            ax.boxplot(values, positions=args.dims, widths=2.5, patch_artist=True,
                       showfliers=False, manage_ticks=False,
                       boxprops=dict(facecolor=color, edgecolor=color, alpha=0.2),
                       medianprops=dict(color=color), whiskerprops=dict(color=color), capprops=dict(color=color))
            ax.plot(args.dims, [np.median(v) for v in values], 'o-', color=color, label=kind)
            for d, v in zip(args.dims, values):
                ax.scatter([d]*len(v), v, s=12, color=color, alpha=0.5)
        # Standard CNN experiments use ten-dimensional channel prototypes.
        ax.axvspan(7, 13, color='#0072B2', alpha=0.10, zorder=0)
        ax.axvline(10, color='#0072B2', linestyle='--', linewidth=1.2, zorder=1)
        ax.text(10, 0.98, 'Experiment dimension: 10',
                transform=ax.get_xaxis_transform(), ha='left', va='top',
                fontsize=14, color='#0072B2',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
        ax.set_title(names[index], fontsize=19, fontweight='normal')
        ax.tick_params(axis='both', labelsize=14)
        ax.set_xticks(args.dims)
        for tick, dimension in zip(ax.get_xticklabels(), args.dims):
            if dimension == 10:
                tick.set_color('#0072B2')
                tick.set_fontweight('bold')
        ax.margins(y=0.18)
        ax.set_xlabel('Prototype dimension per channel', fontsize=17)
        ax.set_ylabel('Test accuracy (%)', fontsize=17)
        ax.grid(axis='y', alpha=0.2)
    fig.tight_layout()
    fig.savefig(destination, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--projections', nargs='+', choices=['linear'], default=['linear'])
    parser.add_argument('--dims', nargs='+', type=int, default=list(range(10, 101, 10)))
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/experiments/cnn_reference_dimension')
    args = parser.parse_args()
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
    for projection_type in dict.fromkeys(args.projections):
        for dimension in args.dims:
            for seed in args.seeds:
                path = output / f'model_{projection_type}_dim{dimension}_seed{seed}.pt'
                if path.exists():
                    record = torch.load(path, map_location='cpu', weights_only=True)
                    if (record.get('fingerprint') != code or record.get('status') != 'complete'
                            or record.get('projection_type') != projection_type or record.get('seed') != seed or record.get('reference_dimension') != dimension):
                        raise ValueError(f'Incompatible checkpoint: {path}')
                    print(f'SKIP: {path}', flush=True)
                elif args.plot_only:
                    raise FileNotFoundError(f'Missing checkpoint: {path}; no training started')
                else:
                    print(f'RUN: {projection_type}: reference dimension={dimension}, seed={seed}', flush=True)
                    record = train(args, dimension, seed, path, code, projection_type)
                records.append({k: v for k, v in record.items() if k not in ('state_dict', 'references', 'options')})
                # Rebuild summary from completed checkpoints, including earlier subsets.
                all_records = [torch.load(p, map_location='cpu', weights_only=True)
                               for p in sorted(output.glob('model_linear_dim*_seed*.pt'))]
                write_csv(output / 'runs.csv', all_records)
    tag = '_'.join(args.projections) + '_dims' + '_'.join(map(str, args.dims)) + '_seeds' + '_'.join(map(str, args.seeds))
    destination = output / f'accuracy_boxplots_{tag}.png'
    plot(records, args, destination)
    print(f'Plot: {destination}\nModels and CSV: {output}')


if __name__ == '__main__':
    main()
