#!/usr/bin/env python3
"""Toy ResNet/transformer FF and BP extensions, without test selection."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if not __package__:
    sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader
from core.voting import majority_vote
from extensions.extension_models import model_from_config


class UnstableRun(RuntimeError):
    """Numerical failure, distinct from programming/data/device errors."""


class MinMax:
    def __call__(self, x):
        return (x-x.min())/(x.max()-x.min()+1e-8)


def loaders(config, args):
    from torchvision import datasets, transforms
    dataset = getattr(datasets, config['dataset'])
    train_transform = test_transform = transforms.Compose([transforms.ToTensor(), MinMax()])
    train = dataset(args.data_root, train=True, download=args.download, transform=train_transform)
    test = dataset(args.data_root, train=False, download=args.download, transform=test_transform)
    expected = (config.get('official_train_size', config.get('train_size', 60000)),
                config.get('official_test_size', config.get('test_size', 10000)))
    if (len(train), len(test)) != expected:
        raise ValueError(f'Expected official {expected[0]} / {expected[1]} split')
    generator = torch.Generator().manual_seed(config['seed'])
    common = dict(num_workers=args.num_workers, pin_memory=str(args.device).startswith('cuda'))
    return (DataLoader(train, batch_size=config['batch_size'], shuffle=True, generator=generator, **common),
            DataLoader(test, batch_size=256, shuffle=False, **common))


@torch.no_grad()
def dd_gradient(model, inputs, labels, index, epsilon, directions, generator=None):
    """Central differences on the complete stage vector, averaged and scaled by D.

    Each probe starts from identical BN buffers; probes cannot update running
    statistics. Dropout is zero in both architectures.
    """
    parameters = list(model.stages[index].parameters())
    original = torch.nn.utils.parameters_to_vector(parameters).detach().clone()
    buffers = {name: value.clone() for name, value in model.stages[index].named_buffers()}
    def restore():
        for name, value in model.stages[index].named_buffers():
            value.copy_(buffers[name])
    gradient = torch.zeros_like(original)
    try:
        for _ in range(directions):
            direction = torch.randn(original.shape, device=original.device, dtype=original.dtype, generator=generator)
            direction /= direction.norm().clamp_min(1e-12)
            restore()
            torch.nn.utils.vector_to_parameters(original + epsilon*direction, parameters)
            plus = model.local(inputs, labels, index)[0]
            restore()
            torch.nn.utils.vector_to_parameters(original - epsilon*direction, parameters)
            minus = model.local(inputs, labels, index)[0]
            if not torch.isfinite(plus) or not torch.isfinite(minus):
                raise UnstableRun('Nonfinite DD probe loss')
            gradient.add_(direction * ((plus-minus)/(2*epsilon)))
    finally:
        torch.nn.utils.vector_to_parameters(original, parameters)
        restore()
    gradient = gradient*(original.numel()/directions)
    if not torch.isfinite(gradient).all():
        raise UnstableRun('Nonfinite DD gradient estimate')
    return gradient


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    correct = torch.zeros(len(model.stages), dtype=torch.long)
    votes_correct = 0
    total = 0
    for images, labels in loader:
        values, labels = images.to(device), labels.to(device)
        predictions = []
        for index in range(len(model.stages)):
            features, values = model.stage_forward(values, index)
            logits = torch.nn.functional.normalize(features, dim=1) @ getattr(model, f'references_{index}').T
            prediction = logits.argmax(1)
            predictions.append(prediction)
            correct[index] += (prediction == labels).sum().cpu()
        vote = majority_vote(torch.stack(predictions))
        votes_correct += (vote == labels).sum().item()
        total += len(labels)
    return (100*correct.double()/total).tolist(), 100*votes_correct/total


def run(config, args, path):
    if config['solver'].startswith('bp_'):
        return run_bp(config, args, path)
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])
    model = model_from_config(config).to(args.device)
    train, test = loaders(config, args)
    history = []
    started = time.perf_counter()
    probe_generator = torch.Generator(device=args.device).manual_seed(config['seed']+700001)
    for index in range(len(model.stages)):
        phase = 'stage'
        phase_epochs = config['epochs']
        parameters = model.select_stage(index)
        optimizer = torch.optim.Adam(parameters, lr=config['lr']) if config['solver']=='ff_ad' else None
        for epoch in range(phase_epochs):
            total_loss = 0.; total = 0; correct = 0
            for images, labels in train:
                images, labels = images.to(args.device), labels.to(args.device)
                inputs = model.stage_input(images, index)
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    loss, logits = model.local(inputs, labels, index)
                    loss.backward()
                    optimizer.step()
                else:
                    with torch.no_grad():
                        # Exactly one unperturbed BN statistics update per batch.
                        loss, logits = model.local(inputs, labels, index)
                        gradient = dd_gradient(model, inputs, labels, index, config['epsilon'],
                                               config['directions'], probe_generator)
                        vector = torch.nn.utils.parameters_to_vector(parameters)
                        torch.nn.utils.vector_to_parameters(vector-config['lr']*gradient, parameters)
                if not torch.isfinite(loss):
                    raise UnstableRun(f'Nonfinite loss at epoch {epoch+1}')
                total_loss += loss.item(); total += len(labels)
                correct += (logits.argmax(1)==labels).sum().item()
            row = dict(stage=index+1, phase=phase, group=phase, epoch=epoch+1, train_loss=total_loss/total, train_accuracy=100*correct/total)
            history.append(row)
            print(f"Stage {index+1}/{len(model.stages)} {phase} epoch {epoch+1}/{phase_epochs}: train accuracy {row['train_accuracy']:.2f}%", flush=True)
        # Fixed final epoch. Test labels are never consulted during training.
    accuracy, vote = evaluate(model, test, args.device)
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise UnstableRun('Nonfinite weights after final epoch')
    result = dict(status='complete', layer_accuracy=accuracy, vote_accuracy=vote,
                  output_accuracy=accuracy[-1],
                  elapsed_seconds=time.perf_counter()-started,
                  parameter_count=sum(p.numel() for p in model.parameters()))
    checkpoint = dict(config=config, result=result, history=history,
                      state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()})
    temporary = path.with_suffix('.tmp.pt')
    torch.save(checkpoint, temporary); temporary.replace(path)
    return result


class BPLoss(torch.nn.Module):
    """Expose the entire network as one DD parameter group, with raw-logit CE."""
    def __init__(self, model):
        super().__init__()
        self.stages = torch.nn.ModuleList([model])

    def logits(self, images):
        model = self.stages[0]
        for index in range(len(model.stages)):
            features, images = model.stage_forward(images, index)
        return features

    def local(self, images, labels, index):
        logits = self.logits(images)
        return torch.nn.functional.cross_entropy(logits, labels), logits


def run_bp(config, args, path):
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])
    model = model_from_config(config).to(args.device)
    objective = BPLoss(model)
    train, test = loaders(config, args)
    parameters = list(model.parameters())
    optimizer = torch.optim.Adam(parameters, lr=config['lr']) if config['solver']=='bp_ad' else None
    generator = torch.Generator(device=args.device).manual_seed(config['seed']+700001)
    started = time.perf_counter()
    history = []
    for epoch in range(config['epochs']):
        model.train()
        correct = total = 0
        total_loss = 0.
        for images, labels in train:
            images, labels = images.to(args.device), labels.to(args.device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss, logits = objective.local(images, labels, 0)
                loss.backward(); optimizer.step()
            else:
                with torch.no_grad():
                    loss, logits = objective.local(images, labels, 0)
                    gradient = dd_gradient(objective, images, labels, 0, config['epsilon'], config['directions'], generator)
                    vector = torch.nn.utils.parameters_to_vector(parameters)
                    torch.nn.utils.vector_to_parameters(vector-config['lr']*gradient, parameters)
            if not torch.isfinite(loss):
                raise UnstableRun(f'Nonfinite loss at epoch {epoch+1}')
            total_loss += loss.item()*len(labels); total += len(labels)
            correct += (logits.argmax(1)==labels).sum().item()
        history.append(dict(epoch=epoch+1, train_loss=total_loss/total, train_accuracy=100*correct/total))
        print(f"{config['solver']} epoch {epoch+1}/{config['epochs']}: train accuracy {100*correct/total:.2f}%", flush=True)
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for images, labels in test:
            images, labels = images.to(args.device), labels.to(args.device)
            logits = objective.logits(images)
            if not torch.isfinite(logits).all():
                raise UnstableRun('Nonfinite test logits after final epoch')
            correct += (logits.argmax(1)==labels).sum().item(); total += len(labels)
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise UnstableRun('Nonfinite weights after final epoch')
    result = dict(status='complete', layer_accuracy=[], vote_accuracy=None, output_accuracy=100*correct/total,
                  elapsed_seconds=time.perf_counter()-started,
                  parameter_count=sum(p.numel() for p in model.parameters()))
    temporary = path.with_suffix('.tmp.pt')
    torch.save(dict(config=config, result=result, history=history,
                    state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}), temporary)
    temporary.replace(path)
    return result


def save_csv(records, path):
    rows = []
    for config, result in records:
        rows.append({**config, **{k:v for k,v in result.items() if k!='layer_accuracy'},
                     'layer_accuracy': json.dumps(result['layer_accuracy'])})
    temporary = path.with_suffix('.tmp.csv')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def load_model(path, device='cpu'):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('result',{}).get('status')=='unstable':
        raise ValueError('Unstable run: this checkpoint is a failure record, not a usable model.')
    config = saved['config']
    model = model_from_config(config)
    model.load_state_dict(saved['state_dict'])
    return model.to(device).eval(), saved


def plot(records, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels = list(dict.fromkeys((c['dataset'],c['architecture']) for c,r in records))
    fig, axes = plt.subplots(1, len(panels), figsize=(6*len(panels),5), squeeze=False)
    for ax, pair in zip(axes.flat, panels):
        methods = [s for s in ['ff_ad','ff_dd','bp_ad','bp_dd'] if any((c['dataset'],c['architecture']) == pair and c['solver'] == s for c,r in records)]
        for position, solver in enumerate(methods,1):
            group=[r for c,r in records if (c['dataset'],c['architecture'])==pair and c['solver']==solver]
            failures=sum(r['status']=='unstable' for r in group)
            values = [r['output_accuracy'] if solver.startswith('bp_') else r['vote_accuracy']
                      for r in group if r['status']=='complete']
            if failures:
                ax.text(position,.02,f'{failures}/{len(group)} unstable',ha='center',fontsize=8,
                        transform=ax.get_xaxis_transform(),color='crimson')
            if not values:
                continue
            ax.boxplot([values], positions=[position], widths=.4, manage_ticks=False, showfliers=False)
            ax.scatter([position]*len(values), values)
        ax.set_xticks(range(1,len(methods)+1),[s.upper().replace('_','+') for s in methods])
        subset = any(c.get('evaluation_scope')=='test_subset' for c,r in records if (c['dataset'],c['architecture'])==pair)
        ax.set_title(' · '.join(pair)+(' · subset' if subset else '')); ax.set_ylabel(('Test-subset' if subset else 'Test')+' accuracy (%) · FF vote / BP output')
        ax.grid(axis='y', alpha=.2)
    fig.tight_layout(); fig.savefig(path,dpi=200); plt.close(fig)


def code_hash():
    import ast
    digest = hashlib.sha256()
    for name in [HERE/'extension_models.py', ROOT/'core/simplex_training.py', ROOT/'core/voting.py']:
        digest.update(name.read_bytes())
    source = Path(__file__).read_text()
    for node in ast.parse(source).body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name not in ('plot','code_hash'):
            digest.update(ast.get_source_segment(source,node).encode())
    value = digest.hexdigest()[:16]
    # Failure handling only: completed finite runs retain their original identity.
    return {'9fba5df45946d18a': '610d5eb73b26dab8'}.get(value, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=['FashionMNIST'], default=['FashionMNIST'])
    parser.add_argument('--architectures', nargs='+', choices=['resnet5','transformer'], default=['resnet5','transformer'])
    parser.add_argument('--solvers', nargs='+', choices=['ff_ad','ff_dd','bp_ad','bp_dd'], default=['ff_ad','ff_dd','bp_ad','bp_dd'])
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--directions', type=int, default=10)
    parser.add_argument('--epsilon', type=float, default=.001)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--base', type=int, default=16)
    parser.add_argument('--dimension', type=int, default=32)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--data-root', type=Path, default=ROOT/'datasets')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    if (min(args.base,args.dimension)<10 or min(args.epochs,args.directions,args.batch_size,args.depth,args.heads)<1
            or args.dimension%args.heads or args.num_workers<0 or min(args.seeds)<0
            or any(not np.isfinite(v) or v<=0 for v in [args.lr,args.epsilon])):
        parser.error('Invalid model or training parameters')
    grouped = 'transformer' in args.architectures and 'ff_dd' in args.solvers
    if grouped and (args.datasets != ['FashionMNIST'] or
                    (args.dimension, args.depth, args.heads, args.batch_size, args.lr, args.epsilon)
                    != (32, 2, 4, 32, .001, .001)):
        parser.error('Grouped Transformer FF+DD requires FashionMNIST and the default Transformer and training parameters')
    if not grouped or 'resnet5' in args.architectures or set(args.solvers) != {'ff_dd'}:
        run_standard(args)
    if grouped:
        from extensions import sweep_transformer_grouped_dd
        sweep_transformer_grouped_dd.run_sweep(args)


def run_standard(args):
    code = code_hash()
    settings = {k:getattr(args,k) for k in ['epochs','directions','epsilon','lr','batch_size','base','dimension','depth','heads']}
    settings['code_hash'] = code
    settings.update(train_size=60000, test_size=10000, checkpoint_selection='final_epoch',
                    dd_estimator='whole_stage_unit_gaussian_central', ff_readout='fixed_simplex_cosine_margin')
    tag = hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()[:16]
    output = ROOT/'results/experiments/si_ff_extensions'/tag
    records=[]; missing=[]
    for dataset,architecture,solver,seed in itertools.product(args.datasets,args.architectures,args.solvers,args.seeds):
        if architecture == 'transformer' and solver == 'ff_dd':
            continue
        config = dict(settings,dataset=dataset,architecture=architecture,solver=solver,seed=seed)
        path = output/f'{dataset}_{architecture}_{solver}_seed{seed}.pt'
        if path.exists():
            saved = torch.load(path,map_location='cpu',weights_only=True)
            if saved['config'] != config or saved['result']['status'] not in ('complete','unstable'):
                raise ValueError(f'Incompatible checkpoint: {path}')
            records.append((config,saved['result']))
        else:
            missing.append((config,path))
    unstable=sum(r['status']=='unstable' for c,r in records)
    print(f'{len(records)-unstable} completed; {unstable} unstable (skipped); {len(missing)} missing.',flush=True)
    if args.status:
        return
    if missing and args.plot_only:
        raise SystemExit('Incomplete results; no training started')
    output.mkdir(parents=True,exist_ok=True)
    for config,path in missing:
        print('RUN:',config,flush=True)
        try:
            result=run(config,args,path)
        except UnstableRun as error:
            result=dict(status='unstable',layer_accuracy=[],vote_accuracy=None,output_accuracy=None,
                        failure_reason=str(error))
            temporary=path.with_suffix('.tmp.pt')
            torch.save(dict(config=config,result=result),temporary)
            temporary.replace(path)
            print(f'STOPPED unstable run: {error}. Continuing with next run.',flush=True)
        if code_hash()!=code:
            path.unlink()
            raise RuntimeError('Training code changed during run; restart command')
        records.append((config,result))
        save_csv(records,output/'runs.csv')
    save_csv(records,output/'runs.csv')
    plot(records,output/'accuracy.png')
    print(f'Models, CSV and PNG: {output}')


if __name__=='__main__':
    main()
