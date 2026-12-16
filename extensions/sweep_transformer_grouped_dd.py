#!/usr/bin/env python3
"""Denis-style Q/K/V/O round-robin and separate FFN phases on our SI Transformer.

Retains our raw residuals, mean-token readout and summed margin loss. This is
an adaptation of Denis's schedule, not a replica of his CLS-based architecture.
No early stopping/test selection. Existing SI checkpoints are read-only.
LayerNorm affine parameters stay frozen.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parent))

from extensions import sweep_resnet_transformer as si
from extensions.extension_models import model_from_config
from core.simplex_training import make_simplex_etf
from extensions.transformer_dd_groups import BLOCK_PARTS, group_parameters, parameter_inventory
from core.run_paths import run_dir


def signature():
    digest = hashlib.sha256()
    for path in [Path(__file__), HERE/'extension_models.py', HERE/'sweep_resnet_transformer.py',
                 si.ROOT/'core/simplex_training.py', si.ROOT/'core/voting.py', HERE/'transformer_dd_groups.py']:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def margin(features, labels, references):
    logits = F.normalize(features, dim=1) @ references.T
    correct = logits.gather(1, labels[:, None])
    return F.relu(.3 + logits-correct).sum(), logits


@torch.no_grad()
def update(parameters, loss_fn, config, generator):
    """One spherical central-DD estimate per selected group; exact restoration."""
    originals = [p.clone() for p in parameters]
    gradients = [torch.zeros_like(p) for p in parameters]
    n = sum(p.numel() for p in parameters)
    try:
        for _ in range(config['directions']):
            directions = [torch.randn(p.shape, device=p.device, dtype=p.dtype,
                                      generator=generator) for p in parameters]
            norm = torch.sqrt(sum(u.square().sum() for u in directions)).clamp_min(1e-12)
            directions = [u/norm for u in directions]
            for p, original, u in zip(parameters, originals, directions):
                p.copy_(original + config['epsilon']*u)
            plus = loss_fn()
            for p, original, u in zip(parameters, originals, directions):
                p.copy_(original - config['epsilon']*u)
            minus = loss_fn()
            if not torch.isfinite(plus) or not torch.isfinite(minus):
                raise si.UnstableRun('Nonfinite grouped DD probe loss')
            derivative = (plus-minus)/(2*config['epsilon'])
            for gradient, u in zip(gradients, directions):
                gradient.add_(derivative*u)
    finally:
        for p, original in zip(parameters, originals):
            p.copy_(original)
    for p, original, gradient in zip(parameters, originals, gradients):
        value = original-config['lr']*(n/config['directions'])*gradient
        if not torch.isfinite(value).all():
            raise si.UnstableRun('Nonfinite grouped DD update')
        p.copy_(value)


def attention_features(block, tokens):
    return block.attention_features(tokens)


def local_features(block, tokens, part):
    attention = attention_features(block, tokens)
    if part in ('q', 'k', 'v', 'o'):
        return attention.mean(1)
    hidden = block.mlp_hidden(attention)
    if part == 'f1':
        return hidden.mean(1)  # local reference before GELU
    return (attention + block.mlp_out(F.gelu(hidden))).mean(1)


def run(config, args, path):
    seed = config['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = model_from_config(config).to(args.device)
    model.eval(); model.requires_grad_(False)
    inventory = parameter_inventory(model)
    print('DD parameter inventory:', json.dumps(inventory), flush=True)
    train, test = si.loaders(config, args)
    generator = torch.Generator(device=args.device).manual_seed(seed+700001)
    history = []; auxiliary = {}; started = time.perf_counter()
    for index, stage in enumerate(model.stages):
        refs = getattr(model, f'references_{index}')
        is_block = hasattr(stage, 'attention')
        if is_block:
            f1_ref = make_simplex_etf(10, stage.mlp_in.out_features, seed+100003+index).to(args.device)
            auxiliary[f'f1_references_{index}'] = f1_ref.cpu()
            phases = [('attention', ('q', 'k', 'v', 'o')), ('f1', ('f1',)), ('f2', ('f2',))]
        else:
            phases = [('stage', ('stage',))]
        for phase, parts in phases:
            for epoch in range(config['epochs']):
                # Denis's attention schedule: a full loader pass for each Q/K/V/O.
                for part in parts:
                    parameters = group_parameters(stage, part) if is_block else list(stage.parameters())
                    reference = f1_ref if part == 'f1' else refs
                    total = correct = 0; loss_sum = 0.
                    for images, labels in train:
                        images, labels = images.to(args.device), labels.to(args.device)
                        with torch.no_grad():
                            inputs = model.stage_input(images, index)
                            def objective():
                                features = (local_features(stage, inputs, part) if is_block
                                            else model.stage_forward(inputs, index)[0])
                                return margin(features, labels, reference)
                            loss, logits = objective()
                            if not torch.isfinite(loss):
                                raise si.UnstableRun(f'Nonfinite loss: stage {index}, {part}')
                            update(parameters, lambda: objective()[0], config, generator)
                        total += len(labels); loss_sum += loss.item()
                        correct += (logits.argmax(1)==labels).sum().item()
                    row = dict(stage=index+1, phase=phase, group=part, epoch=epoch+1,
                               train_loss=loss_sum/total, train_accuracy=100*correct/total)
                    history.append(row)
                    print(f"seed {seed} stage {index+1} {part} epoch {epoch+1}/{config['epochs']}: "
                          f"train accuracy {row['train_accuracy']:.2f}%", flush=True)
    layers, vote = si.evaluate(model, test, args.device)
    result = dict(status='complete', layer_accuracy=layers, vote_accuracy=vote,
                  output_accuracy=layers[-1], elapsed_seconds=time.perf_counter()-started,
                  parameter_count=inventory['total_parameters'],
                  optimized_parameter_count=inventory['updated_parameters'],
                  frozen_parameter_count=inventory['frozen_parameters'],
                  training_passes=len(history), ff_dd_schedule='grouped')
    saved = dict(config=config, result=result, history=history, auxiliary=auxiliary,
                 parameter_inventory=inventory,
                 state_dict={k:v.cpu() for k,v in model.state_dict().items()})
    temporary = path.with_suffix('.tmp.pt'); torch.save(saved, temporary); temporary.replace(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--directions', type=int, default=10)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--data-root', type=Path, default=si.ROOT/'datasets')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    if min(args.epochs,args.directions)<1 or min(args.seeds)<0 or args.num_workers<0:
        parser.error('Invalid training arguments')
    run_sweep(args)


def run_sweep(args):
    base = dict(dataset='FashionMNIST', architecture='transformer', solver='ff_dd',
                epochs=args.epochs, directions=args.directions, epsilon=.001, lr=.001,
                batch_size=32, base=16, dimension=32, depth=2, heads=4,
                train_size=60000, test_size=10000, checkpoint_selection='final_epoch',
                dd_estimator='denis_qkvo_round_robin_f1_f2', code_hash=signature(),
                ff_readout='fixed_simplex_cosine_margin', layernorm='frozen',
                layernorm_update_schedule='none')
    tag = hashlib.sha256(json.dumps(base,sort_keys=True).encode()).hexdigest()[:16]
    output = si.ROOT/'results/experiments/transformer_grouped_ffdd_frozen'/tag
    records = []; missing = []
    for seed in args.seeds:
        config = dict(base, seed=seed)
        path = output/f'FashionMNIST_transformer_ff_dd_seed{seed}.pt'
        if path.exists():
            saved = torch.load(path,map_location='cpu',weights_only=True)
            if saved['config'] != config or saved['result']['status'] not in ('complete','unstable'):
                raise ValueError(f'Incompatible checkpoint: {path}')
            records.append((config,saved['result']))
        else:
            missing.append((config,path))
    print(f'{len(records)} existing (including unstable); {len(missing)} missing. Results: {output}',flush=True)
    if args.status:
        return
    if args.plot_only and missing:
        raise SystemExit('Missing grouped FF-DD runs; no training started')
    if missing and args.device.startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable here. Run this command on the GPU machine.')
    output.mkdir(parents=True,exist_ok=True)
    for config,path in missing:
        try:
            result = run(config,args,path)
        except si.UnstableRun as error:
            result = dict(status='unstable',layer_accuracy=[],vote_accuracy=None,
                          output_accuracy=None,failure_reason=str(error))
            temporary=path.with_suffix('.tmp.pt')
            torch.save(dict(config=config,result=result),temporary); temporary.replace(path)
            print(f'Stopped unstable seed {config["seed"]}: {error}',flush=True)
        if signature()!=base['code_hash']:
            raise RuntimeError('Code changed while running; restart with consistent code')
        records.append((config,result)); si.save_csv(records,output/'runs.csv')
    si.save_csv(records,output/'runs.csv')
    # Read existing methods without changing their files or retraining them.
    comparison = list(records)
    try:
        previous = run_dir(si.ROOT/'results/experiments/si_ff_extensions',
                           'extensions/sweep_resnet_transformer.py')
    except FileNotFoundError:
        print('No standard sweep found. Plotting grouped FF-DD only.', flush=True)
        previous = None
    solvers = ('ff_ad', 'bp_ad', 'bp_dd') if previous else ()
    for solver in solvers:
        for seed in args.seeds:
            path = previous/f'FashionMNIST_transformer_{solver}_seed{seed}.pt'
            if not path.exists():
                print(f'Unavailable comparison: {path.name}',flush=True); continue
            saved = torch.load(path,map_location='cpu',weights_only=True)
            keys = ('dataset','architecture','epochs','directions','epsilon','lr','batch_size',
                    'dimension','depth','heads','train_size','test_size')
            if any(saved['config'].get(k)!=base[k] for k in keys):
                print(f'Skipping incompatible comparison: {path.name}',flush=True); continue
            comparison.append((saved['config'],saved['result']))
    si.save_csv(comparison,output/'comparison.csv')
    si.plot(comparison,output/'accuracy_transformer.png')
    print(f'Saved models, CSV and comparison PNG: {output}')


if __name__ == '__main__':
    main()
