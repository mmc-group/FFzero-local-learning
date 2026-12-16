#!/usr/bin/env python3
"""CwComp CNN benchmark with local AD and one-direction DD updates.

The class-wise goodness and cross-entropy are from Papachristodoulou et al.
The 12-channel, 10-class adaptation uses fixed unequal channel groups.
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

SOURCE = 'https://github.com/andreaspapac/CwComp'


# Earlier checkpoints used the same training code and data loader.
PREVIOUS_SIGNATURE = 'a2123f9687301722'


def signature():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def config(dataset, method, seed):
    return dict(dataset=dataset, model='cnn', method=method, seed=seed,
                code_hash=signature(), source=SOURCE, train_size=60000,
                test_size=10000, epochs_per_stage=100, batch_size=256,
                learning_rate=.001, epsilon=.001, directions=int(method=='cwcomp_dd'),
                channels=12, class_channel_groups=(2, 2, 1, 1, 1, 1, 1, 1, 1, 1),
                local_loss='cross_entropy_of_channelwise_squared_activity',
                dd_group='one_complete_stage')


class ConvStage(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 12, 6, padding=2)
        self.bn = nn.BatchNorm2d(12, eps=1e-4)

    def forward(self, x):
        # Source order: convolution, ReLU, max pooling, batch normalization.
        return self.bn(F.max_pool2d(F.relu(self.conv(x)), 2))


def channel_goodness(features):
    """Source CwC goodness: mean squared activity per class channel group."""
    return torch.stack([part.square().mean((1, 2, 3))
                        for part in features.split((2, 2, 1, 1, 1, 1, 1, 1, 1, 1), dim=1)], 1)


class CwComp(nn.Module):
    def __init__(self, dataset):
        super().__init__()
        blocks = [ConvStage(1), ConvStage(12)]
        if dataset == 'FashionMNIST':
            blocks += [nn.Linear(432, 100), nn.Linear(100, 10)]
        else:
            blocks += [nn.Linear(432, 10)]
        self.blocks = nn.ModuleList(blocks)

    def stage(self, x, index):
        if index < 2:
            return self.blocks[index](x)
        x = self.blocks[index](x.flatten(1))
        return F.relu(x) if index < len(self.blocks)-1 else F.softmax(x, dim=1)

    def forward(self, x):
        for index in range(len(self.blocks)):
            x = self.stage(x, index)
        return x


def local_objective(model, x, y, stage):
    output = model.stage(x, stage)
    if stage < 2:
        logits = channel_goodness(output)
    elif stage < len(model.blocks)-1:
        # The benchmark's FashionMNIST-only 100-unit intermediate layer
        # retains the source's class-wise activity objective (10 x 10).
        logits = output.reshape(len(output), 10, 10).square().mean(2)
    else:
        logits = output
    # The source's CwC_CE criterion is CE on class-wise goodness.
    return F.cross_entropy(logits, y)


def apply_update(model, x, y, stage, optimizer, method, generator, epsilon):
    block = model.blocks[stage]
    optimizer.zero_grad(set_to_none=True)
    # Use batch statistics for the local objective, as in the source method.
    # dd_gradient restores BN buffers between its two probes.
    block.train()
    objective = lambda: local_objective(model, x, y, stage)
    if method == 'cwcomp_dd':
        gradients = dd_gradient(block, objective, generator, epsilon)
        for parameter, gradient in zip(block.parameters(), gradients):
            parameter.grad = gradient
        # Commit one unperturbed BN running-statistics update before the
        # optimizer step, matching the AD objective's training forward.
        if stage < 2:
            with torch.no_grad():
                block(x)
    else:
        objective().backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all()
           for p in block.parameters()):
        raise FloatingPointError('Nonfinite CwComp update')
    optimizer.step()


@torch.no_grad()
def evaluate(model, x, y, batch_size, device):
    model.eval()
    correct = 0
    for xb, yb in zip(x.split(batch_size), y.split(batch_size)):
        scores = model(xb.to(device))
        if not torch.isfinite(scores).all():
            raise FloatingPointError('Nonfinite CwComp test output')
        correct += (scores.argmax(1) == yb.to(device)).sum().item()
    return 100 * correct / len(y)


def train(c, data, device):
    torch.manual_seed(c['seed'])
    model = CwComp(c['dataset']).to(device)
    generator = torch.Generator(device=device).manual_seed(c['seed'] + 1729)
    train_x, train_y, test_x, test_y = data
    dataset = torch.utils.data.TensorDataset(train_x, train_y)
    history = []
    for stage, block in enumerate(model.blocks):
        if stage == len(model.blocks)-1:
            optimizer = torch.optim.SGD(block.parameters(), lr=c['learning_rate'])
        elif stage >= 2:
            optimizer = torch.optim.Adam(block.parameters(), lr=c['learning_rate'],
                                         betas=(.95, .999))
        else:
            optimizer = torch.optim.Adam(block.parameters(), lr=c['learning_rate'])
        for epoch in range(c['epochs_per_stage']):
            model.train()
            loader = torch.utils.data.DataLoader(
                dataset, batch_size=c['batch_size'], shuffle=True,
                generator=torch.Generator().manual_seed(c['seed']*100003 + stage*1009 + epoch))
            for images, labels in loader:
                inputs = images.to(device)
                labels = labels.to(device)
                with torch.no_grad():
                    for prior in range(stage):
                        model.blocks[prior].eval()
                        inputs = model.stage(inputs, prior).detach()
                apply_update(model, inputs, labels, stage, optimizer,
                             c['method'], generator, c['epsilon'])
            history.append(dict(stage=stage, epoch=epoch+1))
            print(c['dataset'], c['method'], c['seed'], 'stage', stage,
                  'epoch', epoch+1, flush=True)
    accuracy = evaluate(model, test_x, test_y, c['batch_size'], device)
    return dict(config=c, result=dict(status='complete', test_accuracy_percent=accuracy,
                trained_parameters=sum(p.numel() for p in model.parameters()),
                readout='final_supervised_layer'),
                state_dict={k: v.cpu() for k, v in model.state_dict().items()}, history=history)


def benchmark_rows():
    rows = []
    folder = ROOT/'results/experiments/cwcomp'/signature()
    paths = {p.name: p for code in (PREVIOUS_SIGNATURE, signature())
             for p in (folder.parent/code).glob('*.pt')}
    for path in sorted(paths.values()):
        saved = torch.load(path, map_location='cpu', weights_only=True)
        c = saved['config']
        if c != dict(config(c['dataset'], c['method'], c['seed']), code_hash=path.parent.name):
            continue
        if saved['result']['status'] in ('complete', 'unstable'):
            rows.append({**c, **saved['result'], 'source': str(path)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=['MNIST', 'FashionMNIST'],
                        default=['MNIST', 'FashionMNIST'])
    parser.add_argument('--methods', nargs='+', choices=['cwcomp_ad', 'cwcomp_dd'],
                        default=['cwcomp_ad', 'cwcomp_dd'])
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--data-root', type=Path, default=ROOT/'datasets')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    if args.plot_only:
        from plot_comparison import OUTPUT, plot
        plot(args.datasets, ['cnn'], args.seeds, OUTPUT/'cwcomp.png')
        return
    if any(seed < 0 for seed in args.seeds):
        parser.error('Seeds must be nonnegative')
    folder = ROOT/'results/experiments/cwcomp'/signature()
    data = None
    for dataset, method, seed in itertools.product(args.datasets, args.methods, args.seeds):
        c = config(dataset, method, seed)
        path = folder/f'{dataset}_cnn_{method}_seed{seed}.pt'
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
