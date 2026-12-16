#!/usr/bin/env python3
"""Hinton supervised FF protocol on the benchmark MLP.
See hinton_ff_protocol.py and the external/ checkout (third_party/hinton_ff_original/PROVENANCE.txt).
Old simplified runs remain in their original hash directories.
"""
import argparse
import hashlib
import itertools
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import hinton_ff_protocol as protocol

ROOT = Path(__file__).resolve().parent.parent
LEGACY_SIGNATURES = ('d9572ff590a1ae28', 'b2e290cf01c593c7',)


def signature():
    return hashlib.sha256(Path(__file__).read_bytes() + Path(protocol.__file__).read_bytes()).hexdigest()[:16]


def config(dataset, model, seed, epochs=100):
    if model != 'mlp':
        raise ValueError('Hinton FF supports only the MLP benchmark')
    return dict(dataset=dataset, model=model, seed=seed, epochs=epochs,
                method='hinton_ff', batch_size=100, learning_rate=.001,
                threshold='number_of_local_units', train_size=60000, test_size=10000,
                width=50, depth=5, code_hash=signature(),
                readout='sum_goodness_excluding_first_layer', normalization='rms_exp_minus_100',
                source='hinton_ffcode_2023_02_06', split='full_official_training_set',
                negative_labels='neutral_auxiliary_softmax_wrong_class_sampling',
                goodness='sum_square_post_relu', optimizer='ema_gradient_0.9',
                weight_decay=.001, peer_coefficient=.03, auxiliary_lr=.001,
                auxiliary_weight_decay=.003, schedule='constant',
                training_schedule='all_local_layers_each_minibatch_detached')


def checkpoint_config(c, code):
    # Older MLP checkpoints included unused architecture metadata.
    expected = {**c, 'code_hash': code}
    if code != c['code_hash']:
        expected['channels'] = 12
        if c['method'] == 'hinton_ff_dd':
            expected['parameter_grouping'] = 'joint_layer_including_bias_and_bn;all_auxiliary_heads_joint_dd'
    return expected


def overlay(images, labels):
    result = images.clone()
    flat = result.flatten(1)
    flat[:, :10] = .1 if labels is None else 0.
    if labels is not None:
        flat[torch.arange(len(labels), device=labels.device), labels] = 1.
    return result


class HintonFF(nn.Module):
    def __init__(self):
        super().__init__()
        dims = [784] + [50] * 5 + [10]
        self.blocks = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        for block in self.blocks:
            nn.init.normal_(block.weight, std=block.in_features**-.5)
            nn.init.zeros_(block.bias)

    def local_step(self, values, index):
        pre = self.blocks[index](protocol.rms_normalize(values).flatten(1))
        return pre, F.relu(pre)

    def step(self, values, index):
        _, activations = self.local_step(values, index)
        return activations, activations.square().sum(1)

    @torch.no_grad()
    def inputs(self, images, index):
        for i in range(index):
            images, _ = self.step(images,i)
        return images


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    correct = torch.zeros(len(model.blocks),device=device)
    final_correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        scores = []
        for label in range(10):
            h = overlay(images, torch.full_like(labels,label))
            local = []
            for i in range(len(model.blocks)):
                h,g = model.step(h,i)
                local.append(g)
            scores.append(torch.stack(local,dim=1))
        scores = torch.stack(scores,dim=2) # batch, layer, candidate label
        if not torch.isfinite(scores).all():
            raise FloatingPointError('Nonfinite evaluation goodness')
        correct += (scores.argmax(2)==labels[:,None]).sum(0)
        final_correct += (scores[:,1:,:].sum(1).argmax(1)==labels).sum().item()
        total += len(labels)
    return (100*correct/total).tolist(), 100*final_correct/total


def run(c,args):
    torch.manual_seed(c['seed'])
    model = HintonFF().to(args.device)
    return protocol.train(model,c,args,overlay,evaluate)


def benchmark_rows():
    rows={}
    for code in (signature(), *LEGACY_SIGNATURES):
        folder=ROOT/'results/experiments/hinton_ff'/code
        for path in sorted(folder.glob('*_mlp_seed*_e*.pt')):
            saved=torch.load(path,map_location='cpu',weights_only=True)
            c=saved['config']
            if c['model'] != 'mlp':continue
            expected=config(c['dataset'],c['model'],c['seed'])
            expected=checkpoint_config(expected,code)
            if c!=expected or saved['result']['status']!='complete':continue
            rows.setdefault((c['dataset'],c['model'],c['seed']),
                            {**c,**saved['result'],'source':str(path)})
    return list(rows.values())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',choices=['MNIST','FashionMNIST'],default=['MNIST','FashionMNIST'])
    p.add_argument('--models',nargs='+',choices=['mlp'],default=['mlp'])
    p.add_argument('--seeds',nargs='+',type=int,default=list(range(5)))
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--device',default='cuda:1')
    p.add_argument('--num-workers',type=int,default=4)
    p.add_argument('--data-root',type=Path,default=ROOT/'datasets')
    p.add_argument('--download',action='store_true')
    p.add_argument('--status',action='store_true')
    args=p.parse_args()
    if args.epochs<1 or min(args.seeds)<0:p.error('Invalid epochs or seeds')
    folder=ROOT/'results/experiments/hinton_ff'/signature()
    missing=0
    for dataset,model,seed in itertools.product(args.datasets,args.models,args.seeds):
        c=config(dataset,model,seed,args.epochs)
        path=folder/f'{dataset}_{model}_seed{seed}_e{args.epochs}.pt'
        candidates=[path]+[ROOT/'results/experiments/hinton_ff'/code/path.name
                           for code in LEGACY_SIGNATURES]
        completed=next((candidate for candidate in candidates if candidate.exists()),None)
        if completed is not None:
            saved=torch.load(completed,map_location='cpu',weights_only=True)
            expected=checkpoint_config(c,completed.parent.name)
            if saved['config']!=expected or saved['result']['status']!='complete':
                raise ValueError(f'Invalid checkpoint: {completed}')
            print('SKIP:',completed.name);continue
        missing+=1
        if args.status:print('MISSING:',path.name);continue
        folder.mkdir(parents=True,exist_ok=True)
        saved=run(c,args)
        # Training may run long enough for external cleanup to remove an
        # initially empty results directory before the checkpoint is written.
        folder.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix('.tmp');torch.save(saved,temporary);temporary.replace(path)
        print('SAVED:',path,flush=True)
    print('Missing runs:' if args.status else 'Runs completed:',missing)


if __name__=='__main__':main()
