#!/usr/bin/env python3
"""Spatial-label FF-CNN benchmark on the paper's matched CNN architecture.

Method adapted from Scodellaro et al., Scientific Reports (2025),
https://doi.org/10.1038/s41598-025-26235-2. The published Fourier-label idea,
positive/negative squared-activity loss, and candidate-label goodness readout
are used. The exact published Fourier label set is unavailable, so this runner
uses a documented fixed set of modes. The two-convolution BN/pool/linear model,
sequential 100-epoch stage schedule, constant learning rate, and dataset splits
match our FFzero CNN benchmark; they differ from the published FF-CNN setup.
In particular, the published cumulative network loss and learning-rate
cooldown are replaced by independent local stage losses and a fixed rate.
DD is our one-direction central-difference extension, not in the paper.
The authors' source archive is restricted; this is a methods-based adaptation.
"""
import argparse
import ast
import csv
import gzip
import hashlib
import itertools
import math
from pathlib import Path
import struct
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
METHODS = ('ffcnn_ad', 'ffcnn_dd')
DATASETS = ('MNIST', 'FashionMNIST')
LEGACY_SIGNATURES = ('41a4d9cd6d27d7f8',)


def signature():
    # Plotting and CLI changes must not invalidate completed training runs.
    training_nodes = {'config', 'load_idx', 'fourier_labels', 'overlay',
                      'rms_normalize', 'FFCNN', 'local_loss', 'dd_gradient',
                      'train_one', 'evaluate'}
    tree = ast.parse(Path(__file__).read_text())
    digest = hashlib.sha256()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in training_nodes:
            digest.update(ast.dump(node, include_attributes=False).encode())
    return digest.hexdigest()[:16]


def config(dataset, seed, method, epochs=100):
    return dict(dataset=dataset, model='cnn', method=method, seed=seed,
                epochs_per_stage=epochs, train_size=60000, test_size=10000,
                batch_size=256, channels=12, learning_rate=.001,
                epsilon=.001, directions=1 if method.endswith('_dd') else 0,
                dropout=.1 if dataset == 'FashionMNIST' else 0.,
                label_intensity=.35, label_set='fixed_10_fourier_modes_v1',
                interstage_norm='sample_rms_after_bn_pool',
                prediction='candidate_label_goodness_excluding_first_stage',
                code_hash=signature())


def load_idx(root, dataset, train):
    directory = root / dataset / 'raw'
    prefix = 'train' if train else 't10k'
    def read(name):
        path = directory / name
        if path.exists():
            return path.read_bytes()
        with gzip.open(str(path) + '.gz', 'rb') as stream:
            return stream.read()
    images = read(prefix + '-images-idx3-ubyte')
    labels = read(prefix + '-labels-idx1-ubyte')
    magic, n, height, width = struct.unpack_from('>IIII', images)
    label_magic, label_n = struct.unpack_from('>II', labels)
    expected = 60000 if train else 10000
    if (magic, label_magic, n, label_n, height, width) != (2051, 2049, expected, expected, 28, 28):
        raise ValueError(f'Unexpected {dataset} IDX header')
    x = torch.from_numpy(np.frombuffer(images, dtype=np.uint8, offset=16).copy()).reshape(n, 1, 28, 28)
    y = torch.from_numpy(np.frombuffer(labels, dtype=np.uint8, offset=8).copy()).long()
    return TensorDataset(x, y)


def fourier_labels(device):
    # Fixed, distinct 2D Fourier modes; labels do not change across seeds.
    modes = ((1, 0), (0, 1), (1, 1), (1, -1), (2, 0),
             (0, 2), (2, 1), (1, 2), (2, -1), (1, -2))
    axis = torch.arange(28, device=device, dtype=torch.float32) / 28
    yy, xx = torch.meshgrid(axis, axis, indexing='ij')
    patterns = torch.stack([.5 * (1 + torch.cos(2 * math.pi * (kx * xx + ky * yy)
                                                 + (index % 4) * math.pi / 2))
                            for index, (kx, ky) in enumerate(modes)])[:, None]
    return patterns


def overlay(images, labels, patterns, intensity=.35):
    x = images.float().div(255) if images.dtype == torch.uint8 else images.float()
    # Match the paper benchmark's per-image input normalization first.
    x_low = x.amin((1, 2, 3), keepdim=True)
    x_high = x.amax((1, 2, 3), keepdim=True)
    x = (x - x_low) / (x_high - x_low).clamp_min(1e-8)
    mixed = (1 - intensity) * x + intensity * patterns[labels]
    low = mixed.amin((1, 2, 3), keepdim=True)
    high = mixed.amax((1, 2, 3), keepdim=True)
    return (mixed - low) / (high - low).clamp_min(1e-8)


def rms_normalize(x):
    """Pass activity orientation onward, keeping local goodness magnitude local."""
    flat = x.flatten(1)
    scale = flat.square().mean(1, keepdim=True).sqrt().clamp_min(1e-8)
    return (flat / scale).reshape_as(x)


class FFCNN(nn.Module):
    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset
        self.layers = nn.ModuleList([
            nn.Conv2d(1, 12, 6, padding=2),
            nn.Conv2d(12, 12, 6, padding=2),
        ])
        self.norms = nn.ModuleList([nn.BatchNorm2d(12, affine=False) for _ in range(2)])
        dims = (432, 100, 10) if dataset == 'FashionMNIST' else (432, 10)
        self.layers.extend(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        rate = .1 if dataset == 'FashionMNIST' else 0.
        self.dropouts = nn.ModuleList([nn.Dropout(rate) for _ in range(len(self.layers) - 1)])

    def stage(self, x, index):
        layer = self.layers[index]
        raw = layer(x.flatten(1) if index >= 2 else x)
        activation = F.relu(raw)
        goodness = activation.square().flatten(1).sum(1)
        count = activation[0].numel()
        if index < 2:
            propagated = self.dropouts[index](F.max_pool2d(F.relu(self.norms[index](raw)), 2))
        elif index < len(self.layers) - 1:
            propagated = self.dropouts[index](activation)
        else:
            propagated = raw
        if index < len(self.layers) - 1:
            propagated = rms_normalize(propagated)
        return propagated, goodness, count

    def scores(self, images, patterns, intensity=.35):
        scores = []
        for label in range(10):
            assigned = torch.full((len(images),), label, device=images.device, dtype=torch.long)
            x = overlay(images, assigned, patterns, intensity)
            total = torch.zeros(len(images), device=images.device)
            for index in range(len(self.layers)):
                x, goodness, _ = self.stage(x, index)
                if index > 0:  # Source paper excludes the first layer at inference.
                    total = total + goodness
            scores.append(total)
        return torch.stack(scores, dim=1)


def local_loss(positive_goodness, negative_goodness, count):
    # Sigmoidal goodness with the paper's threshold equal to neuron count.
    pos = F.softplus(count - positive_goodness).mean()
    neg = F.softplus(negative_goodness - count).mean()
    return (pos + neg) / 2


@torch.no_grad()
def dd_gradient(layer, objective, generator, epsilon):
    """One central Gaussian direction over every trainable stage parameter."""
    parameters = [p for p in layer.parameters() if p.requires_grad]
    original = torch.nn.utils.parameters_to_vector(parameters).detach().clone()
    direction = torch.randn(original.shape, device=original.device,
                            dtype=original.dtype, generator=generator)
    direction /= direction.norm().clamp_min(torch.finfo(direction.dtype).tiny)
    try:
        torch.nn.utils.vector_to_parameters(original + epsilon * direction, parameters)
        plus = objective().clone()
        torch.nn.utils.vector_to_parameters(original - epsilon * direction, parameters)
        minus = objective().clone()
        if not torch.isfinite(plus) or not torch.isfinite(minus):
            raise FloatingPointError('Nonfinite DD probe loss')
        estimate = original.numel() * (plus - minus) / (2 * epsilon) * direction
    finally:
        torch.nn.utils.vector_to_parameters(original, parameters)
    return [g.reshape_as(p) for g, p in zip(estimate.split([p.numel() for p in parameters]), parameters)]


def train_one(config_, train_set, device):
    torch.manual_seed(config_['seed'])
    model = FFCNN(config_['dataset']).to(device)
    patterns = fourier_labels(device)
    loader = DataLoader(train_set, batch_size=config_['batch_size'], shuffle=True,
                        num_workers=0, pin_memory=device.type == 'cuda')
    generator = torch.Generator(device=device).manual_seed(1009 + config_['seed'])
    start = time.perf_counter()
    for index, layer in enumerate(model.layers):
        optimizer = torch.optim.Adam(layer.parameters(), lr=config_['learning_rate'])
        for epoch in range(config_['epochs_per_stage']):
            model.train()
            for previous in range(min(index, 2)):
                model.norms[previous].eval()
            for previous in range(index):
                model.dropouts[previous].eval()
            if index < 2:
                model.norms[index].eval()  # Identical, fixed BN state during AD and DD objectives.
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                wrong = (labels + torch.randint(1, 10, labels.shape, device=device,
                                                generator=generator)) % 10
                positive = overlay(images, labels, patterns, config_['label_intensity'])
                negative = overlay(images, wrong, patterns, config_['label_intensity'])
                with torch.no_grad():
                    for previous in range(index):
                        positive, _, _ = model.stage(positive, previous)
                        negative, _, _ = model.stage(negative, previous)
                def objective():
                    _, gp, count = model.stage(positive, index)
                    _, gn, _ = model.stage(negative, index)
                    return local_loss(gp, gn, count)

                optimizer.zero_grad(set_to_none=True)
                if config_['method'].endswith('_dd'):
                    gradients = dd_gradient(layer, objective, generator, config_['epsilon'])
                    for parameter, gradient in zip(layer.parameters(), gradients):
                        parameter.grad = gradient
                else:
                    loss = objective()
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite AD local loss')
                    loss.backward()
                optimizer.step()
                if index < 2:
                    model.norms[index].train()
                    with torch.no_grad():
                        model.stage(positive, index)
                        model.stage(negative, index)
                    model.norms[index].eval()
            if not all(torch.isfinite(parameter).all() for parameter in layer.parameters()):
                raise FloatingPointError('Nonfinite trained stage parameters')
            print(f"{config_['dataset']} {config_['method']} seed {config_['seed']} "
                  f'stage {index+1}/{len(model.layers)} epoch {epoch+1}/{config_["epochs_per_stage"]}',
                  flush=True)
    return model, time.perf_counter() - start


@torch.inference_mode()
def evaluate(model, test_set, device, batch_size=256, intensity=.35):
    model.eval()
    patterns = fourier_labels(device)
    loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    correct = 0
    for images, labels in loader:
        scores = model.scores(images.to(device), patterns, intensity)
        if not torch.isfinite(scores).all():
            raise FloatingPointError('Nonfinite candidate-label goodness')
        correct += int((scores.argmax(1) == labels.to(device)).sum())
    return 100 * correct / len(test_set)


def benchmark_rows():
    rows = {}
    for code in (signature(), *LEGACY_SIGNATURES):
        folder = ROOT / 'results/experiments/ffcnn' / code
        for path in sorted(folder.glob('*.pt')):
            saved = torch.load(path, map_location='cpu', weights_only=True)
            c, result = saved['config'], saved['result']
            expected = config(c['dataset'], c['seed'], c['method'])
            expected['code_hash'] = code
            if c != expected or result['status'] not in ('complete', 'unstable'):
                continue
            key = (c['dataset'], c['method'], c['seed'])
            rows.setdefault(key, {**c, **result, 'source': str(path)})
    return list(rows.values())


def save_summary():
    """Write an FF-CNN-only plot without requiring unrelated baseline caches."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output = ROOT / 'results/experiments/ffcnn'
    output.mkdir(parents=True, exist_ok=True)
    rows = benchmark_rows()
    fields = ('dataset', 'method', 'seed', 'status', 'test_accuracy_percent',
              'trainable_parameters', 'source')
    with (output / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields}
                         for row in sorted(rows, key=lambda row: (row['dataset'], row['method'], row['seed'])))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        for position, (method, color) in enumerate((('ffcnn_ad', '#8c564b'),
                                                     ('ffcnn_dd', '#bc6c25')), 1):
            group = [row for row in rows if row['dataset'] == dataset and row['method'] == method]
            values = [float(row['test_accuracy_percent']) for row in group
                      if row['status'] == 'complete']
            if values:
                ax.boxplot([values], positions=[position], widths=.42,
                           showfliers=False, patch_artist=True, manage_ticks=False,
                           boxprops=dict(facecolor=color, alpha=.25),
                           medianprops=dict(color=color, linewidth=2))
                ax.scatter([position] * len(values), values, color=color, s=20, zorder=3)
            unstable = sum(row['status'] == 'unstable' for row in group)
            if len(group) < 5 or unstable:
                note = f'{len(group)}/5 seeds'
                if unstable:
                    note += f'\n{unstable} unstable'
                ax.text(position, .05, note, transform=ax.get_xaxis_transform(),
                        ha='center', va='bottom', fontsize=8, color='gray')
        ax.set_title(dataset)
        ax.set_xticks((1, 2), ('FF-CNN + AD', 'FF-CNN + DD'))
        ax.set_xlim(.5, 2.5)
        ax.set_ylim(0, 100)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Test accuracy (%)')
    fig.suptitle('Adapted FF-CNN benchmark', fontsize=12)
    fig.tight_layout()
    fig.savefig(output / 'accuracy.png', dpi=300)
    plt.close(fig)
    print(f'Saved FF-CNN summary: {output / "summary.csv"} and {output / "accuracy.png"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'datasets')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--plot-only', action='store_true',
                        help='Summarize saved FF-CNN runs without starting training')
    args = parser.parse_args()
    if args.epochs < 1 or not args.seeds or min(args.seeds) < 0:
        parser.error('Epochs must be positive and seeds nonnegative')
    if args.plot_only:
        save_summary()
        return
    device = torch.device(args.device)
    folder = ROOT / 'results/experiments/ffcnn' / signature()
    for dataset, method, seed in itertools.product(args.datasets, args.methods, args.seeds):
        c = config(dataset, seed, method, args.epochs)
        path = folder / f'{dataset}_cnn_{method}_seed{seed}_e{args.epochs}.pt'
        candidates = (path, *(ROOT / 'results/experiments/ffcnn' / code / path.name
                              for code in LEGACY_SIGNATURES))
        completed = next((candidate for candidate in candidates if candidate.exists()), None)
        if completed is not None:
            saved = torch.load(completed, map_location='cpu', weights_only=True)
            expected = {**c, 'code_hash': completed.parent.name}
            if (saved['config'] != expected
                    or saved['result']['status'] not in ('complete', 'unstable')):
                raise ValueError(f'Invalid checkpoint: {completed}')
            print(saved['result']['status'].upper() + ':', completed.name, flush=True)
            continue
        if args.status:
            print('MISSING:', path.name, flush=True)
            continue
        train_set = load_idx(args.data_root, dataset, True)
        test_set = load_idx(args.data_root, dataset, False)
        try:
            model, seconds = train_one(c, train_set, device)
            accuracy = evaluate(model, test_set, device, c['batch_size'], c['label_intensity'])
            result = dict(status='complete', test_accuracy_percent=accuracy,
                          training_seconds=seconds, train_size=len(train_set),
                          test_size=len(test_set),
                          trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                          readout='candidate_label_goodness')
        except FloatingPointError as error:
            model = None
            result = dict(status='unstable', test_accuracy_percent=None,
                          failure=str(error), train_size=len(train_set),
                          test_size=len(test_set),
                          trainable_parameters=sum(p.numel() for p in FFCNN(dataset).parameters()),
                          readout='candidate_label_goodness')
        folder.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        saved = dict(config=c, result=result)
        if model is not None:
            saved['state_dict'] = model.cpu().state_dict()
        torch.save(saved, temporary)
        temporary.replace(path)
        print(f"SAVED: {path} status={result['status']} "
              f"accuracy={result['test_accuracy_percent']}", flush=True)
    if not args.status and args.epochs == 100:
        save_summary()


if __name__ == '__main__':
    main()
