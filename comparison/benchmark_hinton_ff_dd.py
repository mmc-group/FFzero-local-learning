#!/usr/bin/env python3
"""One-direction central DD extension of the Hinton FF baseline.

Keeps the protocol and optimizer; replaces local and auxiliary-head gradients with DD.
This derivative-free variant is our extension, not part of the upstream code.
"""
import argparse
import hashlib
import itertools
from pathlib import Path
import torch
import benchmark_hinton_ff as ad

ROOT = ad.ROOT
LEGACY_SIGNATURES = ('18893ea0e3e02bc0', '9dde3874ead58704',)


def signature():
    return hashlib.sha256(Path(__file__).read_bytes() +
                          Path(ad.__file__).read_bytes() + Path(ad.protocol.__file__).read_bytes()).hexdigest()[:16]


def config(dataset, model, seed, epochs=100):
    return {**ad.config(dataset,model,seed,epochs), 'method':'hinton_ff_dd',
            'code_hash':signature(), 'directions':1, 'epsilon':.001,
            'dd_estimator':'dimension_scaled_unit_gaussian_central',
            'parameter_grouping':'joint_layer_including_bias;all_auxiliary_heads_joint_dd'}


@torch.no_grad()
def dd_gradient(block, objective, generator, epsilon=.001):
    parameters=list(block.parameters())
    original=torch.nn.utils.parameters_to_vector(parameters).detach().clone()
    buffers={name:value.clone() for name,value in block.named_buffers()}
    cpu_rng=torch.get_rng_state()
    cuda_rng=torch.cuda.get_rng_state(original.device) if original.is_cuda else None
    def restore():
        for name,value in block.named_buffers():value.copy_(buffers[name])
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:torch.cuda.set_rng_state(cuda_rng,original.device)
    direction=torch.randn(original.shape,device=original.device,dtype=original.dtype,generator=generator)
    direction/=direction.norm().clamp_min(torch.finfo(direction.dtype).tiny)
    try:
        torch.nn.utils.vector_to_parameters(original+epsilon*direction,parameters)
        restore();plus=objective().clone()
        torch.nn.utils.vector_to_parameters(original-epsilon*direction,parameters)
        restore();minus=objective().clone()
        if not torch.isfinite(plus) or not torch.isfinite(minus):
            raise FloatingPointError('Nonfinite DD probe loss')
        gradient=original.numel()*(plus-minus)/(2*epsilon)*direction
    finally:
        torch.nn.utils.vector_to_parameters(original,parameters)
        restore()
    return [
        g.reshape_as(p) for g,p in zip(gradient.split([p.numel() for p in parameters]),parameters)]


def run(c,args):
    torch.manual_seed(c['seed'])
    model=ad.HintonFF().to(args.device)
    model.requires_grad_(False)
    return ad.protocol.train(model,c,args,ad.overlay,ad.evaluate,dd_gradient)


def benchmark_rows():
    rows={}
    for code in (signature(), *LEGACY_SIGNATURES):
        folder=ROOT/'results/experiments/hinton_ff_dd'/code
        for path in sorted(folder.glob('*_mlp_seed*_e*.pt')):
            saved=torch.load(path,map_location='cpu',weights_only=True)
            c=saved['config']
            if c['model'] != 'mlp':continue
            expected=config(c['dataset'],c['model'],c['seed'])
            expected=ad.checkpoint_config(expected,code)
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
    folder=ROOT/'results/experiments/hinton_ff_dd'/signature()
    missing=0
    for dataset,model,seed in itertools.product(args.datasets,args.models,args.seeds):
        c=config(dataset,model,seed,args.epochs)
        path=folder/f'{dataset}_{model}_seed{seed}_e{args.epochs}.pt'
        candidates=[path]+[ROOT/'results/experiments/hinton_ff_dd'/code/path.name
                           for code in LEGACY_SIGNATURES]
        completed=next((candidate for candidate in candidates if candidate.exists()),None)
        if completed is not None:
            saved=torch.load(completed,map_location='cpu',weights_only=True)
            expected=ad.checkpoint_config(c,completed.parent.name)
            if saved['config']!=expected or saved['result']['status']!='complete':
                raise ValueError(f'Invalid checkpoint: {completed}')
            print('SKIP:',completed.name);continue
        missing+=1
        if args.status:print('MISSING:',path.name);continue
        folder.mkdir(parents=True,exist_ok=True)
        saved=run(c,args)
        folder.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix('.tmp');torch.save(saved,temporary);temporary.replace(path)
        print('SAVED:',path,flush=True)
    print('Missing runs:' if args.status else 'Runs completed:',missing)


if __name__=='__main__':main()
