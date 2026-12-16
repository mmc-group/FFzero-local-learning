#!/usr/bin/env python3
"""Paper-equation DF-O benchmark on FFzero MLP/CNN dimensions.

Distance-Forward's learned label map, nine-negative maximum-margin loss,
and two-layer overlapping local updates are retained. The one-direction
central-DD variant changes only the local gradient estimator. The authors
did not publish executable code with arXiv:2408.14925; this is a paper-based
adaptation, not a reproduction of their reported accuracies.
"""
import argparse
import hashlib
import itertools
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from comparison_data import ROOT, load_data
from benchmark_hinton_ff_dd import dd_gradient

PAPER = 'https://arxiv.org/html/2408.14925'


# Earlier checkpoints used the same training code and data loader.
PREVIOUS_SIGNATURE = '7d5c122c9fbae737'


def signature():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def config(dataset, model, method, seed):
    return dict(dataset=dataset, model=model, method=method, seed=seed,
                code_hash=signature(), source=PAPER, train_size=60000,
                test_size=10000, epochs_per_pair=100, batch_size=256,
                learning_rate=.001, epsilon=.001,
                directions=int(method=='distance_forward_dd'),
                margin=1., negative_regularization=.01, negative_pairs=9,
                label_embedding='learnable_10_by_784', update='two_layer_overlapping',
                readout='sum_candidate_goodness_excluding_first_layer')


class ConvStage(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 12, 6, padding=2)
        self.bn = nn.BatchNorm2d(12)

    def forward(self, x):
        return F.max_pool2d(F.relu(self.bn(self.conv(x))), 2)


class DistanceForward(nn.Module):
    def __init__(self, dataset, kind):
        super().__init__()
        self.kind = kind
        self.label_embedding = nn.Embedding(10, 784)
        nn.init.normal_(self.label_embedding.weight, std=.01)
        if kind == 'mlp':
            dims = [1568]+[50]*5+[10]
            blocks = [nn.Linear(a, b) for a, b in zip(dims, dims[1:])]
        else:
            blocks = [ConvStage(2), ConvStage(12)]
            dims = [432, 100, 10] if dataset == 'FashionMNIST' else [432, 10]
            blocks.extend(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        self.blocks = nn.ModuleList(blocks)

    def input_with_label(self, images, labels):
        label = self.label_embedding(labels)
        if self.kind == 'mlp':
            return torch.cat((images.flatten(1), label), dim=1)
        return torch.cat((images, label.reshape(-1, 1, 28, 28)), dim=1)

    def stage(self, x, index):
        if self.kind == 'cnn' and index < 2:
            return self.blocks[index](x)
        x = F.normalize(x.flatten(1), dim=1)
        return F.relu(self.blocks[index](x))

    def local_goodness(self, x):
        # DF defines goodness as the squared L2 norm, not mean-square activity.
        return x.square().flatten(1).sum(1)

    def score_to(self, images, labels, endpoint, detach_prefix=False):
        x = self.input_with_label(images, labels)
        for index in range(endpoint+1):
            if detach_prefix and index < endpoint-1:
                with torch.no_grad():
                    self.blocks[index].eval()
                    x = self.stage(x, index).detach()
            else:
                x = self.stage(x, index)
        return self.local_goodness(x)

    @torch.no_grad()
    def hard_negative(self, images, labels, endpoint):
        candidates = []
        for candidate in range(10):
            choice = torch.full_like(labels, candidate)
            candidates.append(self.score_to(images, choice, endpoint))
        scores = torch.stack(candidates, dim=1)
        scores.scatter_(1, labels[:, None], -torch.inf)
        return scores.argmax(1)

    @torch.no_grad()
    def candidate_scores(self, images):
        all_scores = []
        for candidate in range(10):
            labels = torch.full((len(images),), candidate, device=images.device,
                                dtype=torch.long)
            x = self.input_with_label(images, labels)
            goodness = 0
            for index in range(len(self.blocks)):
                x = self.stage(x, index)
                if index > 0:
                    goodness = goodness+self.local_goodness(x)
            all_scores.append(goodness)
        return torch.stack(all_scores, dim=1)


class Pair(nn.Module):
    def __init__(self, model, first):
        super().__init__()
        self.blocks = nn.ModuleList([model.blocks[first], model.blocks[first+1]])
        if first == 0:
            self.label_embedding = model.label_embedding


def pair_objective(model, images, labels, first, margin, coefficient):
    endpoint = first+1
    # The paper uses the maximum goodness among N incorrect labels. With
    # ten classes, N=9 exhausts all incorrect labels, so no sampling bias.
    negative = model.hard_negative(images, labels, endpoint)
    positive_score = model.score_to(images, labels, endpoint, detach_prefix=True)
    negative_score = model.score_to(images, negative, endpoint, detach_prefix=True)
    return (F.relu(margin+negative_score-positive_score)
            +coefficient*negative_score).mean()


def update(model, images, labels, first, optimizer, method, generator, c):
    pair = Pair(model, first)
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    objective = lambda: pair_objective(model, images, labels, first,
                                       c['margin'], c['negative_regularization'])
    if method == 'distance_forward_dd':
        gradients = dd_gradient(pair, objective, generator, c['epsilon'])
        for parameter, gradient in zip(pair.parameters(), gradients):
            parameter.grad = gradient
    else:
        objective().backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all()
           for p in pair.parameters()):
        raise FloatingPointError('Nonfinite Distance-Forward update')
    optimizer.step()
    # Commit one clean unperturbed pass to the BN statistics after both
    # AD and DD updates. Probe evaluations never alter running statistics.
    model.train()
    for index in range(first):
        model.blocks[index].eval()
    with torch.no_grad():
        model.score_to(images, labels, first+1)


@torch.no_grad()
def evaluate(model, images, labels, batch_size, device):
    model.eval()
    correct = 0
    for xb, yb in zip(images.split(batch_size), labels.split(batch_size)):
        scores = model.candidate_scores(xb.to(device))
        if not torch.isfinite(scores).all():
            raise FloatingPointError('Nonfinite Distance-Forward test score')
        correct += (scores.argmax(1) == yb.to(device)).sum().item()
    return 100*correct/len(labels)


def train(c, data, device):
    torch.manual_seed(c['seed'])
    model = DistanceForward(c['dataset'], c['model']).to(device)
    generator = torch.Generator(device=device).manual_seed(c['seed']+1729)
    train_x, train_y, test_x, test_y = data
    dataset = torch.utils.data.TensorDataset(train_x, train_y)
    history = []
    for first in range(len(model.blocks)-1):
        pair = Pair(model, first)
        optimizer = torch.optim.Adam(pair.parameters(), lr=c['learning_rate'])
        for epoch in range(c['epochs_per_pair']):
            loader = torch.utils.data.DataLoader(
                dataset, batch_size=c['batch_size'], shuffle=True,
                generator=torch.Generator().manual_seed(c['seed']*100003+first*1009+epoch))
            for images, labels in loader:
                update(model, images.to(device), labels.to(device), first,
                       optimizer, c['method'], generator, c)
            history.append(dict(first_block=first, epoch=epoch+1))
            print(c['dataset'], c['model'], c['method'], c['seed'],
                  'pair', first, 'epoch', epoch+1, flush=True)
    accuracy = evaluate(model, test_x, test_y, c['batch_size'], device)
    return dict(config=c, result=dict(status='complete', test_accuracy_percent=accuracy,
                trained_parameters=sum(p.numel() for p in model.parameters()),
                readout=c['readout']),
                state_dict={k: v.cpu() for k, v in model.state_dict().items()}, history=history)


def benchmark_rows():
    rows = []
    folder = ROOT/'results/experiments/distance_forward'/signature()
    paths = {p.name: p for code in (PREVIOUS_SIGNATURE, signature())
             for p in (folder.parent/code).glob('*.pt')}
    for path in sorted(paths.values()):
        saved = torch.load(path, map_location='cpu', weights_only=True)
        c = saved['config']
        if c != dict(config(c['dataset'], c['model'], c['method'], c['seed']), code_hash=path.parent.name):
            continue
        if saved['result']['status'] in ('complete', 'unstable'):
            rows.append({**c, **saved['result'], 'source': str(path)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=['MNIST', 'FashionMNIST'],
                        default=['MNIST', 'FashionMNIST'])
    parser.add_argument('--models', nargs='+', choices=['mlp', 'cnn'], default=['mlp', 'cnn'])
    parser.add_argument('--methods', nargs='+',
                        choices=['distance_forward_ad', 'distance_forward_dd'],
                        default=['distance_forward_ad', 'distance_forward_dd'])
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--data-root', type=Path, default=ROOT/'datasets')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    if args.plot_only:
        from plot_comparison import OUTPUT, plot
        plot(args.datasets, args.models, args.seeds, OUTPUT/'distance_forward.png')
        return
    if any(seed < 0 for seed in args.seeds):
        parser.error('Seeds must be nonnegative')
    folder = ROOT/'results/experiments/distance_forward'/signature()
    data = None
    for dataset, model, method, seed in itertools.product(
            args.datasets, args.models, args.methods, args.seeds):
        c = config(dataset, model, method, seed)
        path = folder/f'{dataset}_{model}_{method}_seed{seed}.pt'
        previous = folder.parent/PREVIOUS_SIGNATURE/path.name
        existing = path if path.exists() else previous
        if existing.exists():
            saved = torch.load(existing, map_location='cpu', weights_only=True)
            if saved['config'] != dict(c, code_hash=existing.parent.name):
                raise ValueError(f'Checkpoint configuration differs: {path}')
            print('SKIP:', path.name)
            continue
        if args.status:
            print('MISSING:', path.name)
            continue
        if data is None or current_dataset != dataset:
            data = load_data(dataset, args.data_root, args.download)
            current_dataset = dataset
        print('RUN:', path.name, flush=True)
        try:
            saved = train(c, data, args.device)
        except FloatingPointError as exc:
            saved = dict(config=c, result=dict(status='unstable',
                         test_accuracy_percent=None, error=str(exc)))
        folder.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        torch.save(saved, temporary)
        temporary.replace(path)
        print('SAVED:', path, flush=True)


if __name__ == '__main__':
    main()
