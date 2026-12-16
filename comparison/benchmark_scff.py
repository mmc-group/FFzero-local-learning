#!/usr/bin/env python3
"""Authors' SCFF protocol adapted to the benchmark MLP, plus full DD training.

Use --status or --plot-only to inspect results without training.
"""
import argparse
import hashlib
import itertools
from pathlib import Path
import torch
import scff_protocol as protocol
import benchmark_hinton_ff_dd as dd_source

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = '4ee4537139a321a4927e385e1f04155817a42510'
# Earlier runners used the same MLP training and DD estimator.
COMPATIBLE_SIGNATURES = ('188374cf23667570', 'b417540a879fa271', 'a017b2431cf2977e', 'de55b43114d950f6', '47df35d354466b93')


def signature():
    return hashlib.sha256(Path(__file__).read_bytes()+Path(protocol.__file__).read_bytes()
                          +Path(dd_source.__file__).read_bytes()).hexdigest()[:16]


def config(dataset,model,method,seed):
    if model != 'mlp':
        raise ValueError('SCFF supports only the MLP benchmark')
    return dict(dataset=dataset,model=model,method=method,seed=seed,code_hash=signature(),
                upstream=UPSTREAM,width=50,depth=5,train_size=60000,test_size=10000,
                stages=protocol.settings(),epochs=100,batch_size=100,readout_batch_size=64,
                readout_epochs=100,readout=('frozen_features_supervised_linear_DD'
                    if method=='scff_dd' else 'frozen_features_supervised_linear_AD'),
                schedule='greedy',
                learning_rate=.001,learning_rate_schedule='constant',
                directions=1 if method=='scff_dd' else 0,epsilon=.001,
                dd_estimator='dimension_scaled_unit_gaussian_central',
                parameter_grouping='joint_local_layer_including_bias')


def checkpoint_config(c, code):
    expected = {**c, 'code_hash': code}
    if code in COMPATIBLE_SIGNATURES:
        # Legacy MLP metadata included unused convolution settings.
        expected.update(channels=12, parameter_grouping='joint_local_layer_including_bias_and_bn')
    return expected


def benchmark_rows():
    rows={}
    accepted = (signature(), *COMPATIBLE_SIGNATURES)
    for code in accepted:
        folder=ROOT/'results/experiments/scff'/code
        for path in sorted(folder.glob('*_mlp_*.pt')):
            saved=torch.load(path,map_location='cpu',weights_only=True)
            c=saved['config']
            if c['model'] != 'mlp' or c.get('code_hash') not in accepted:
                continue
            expected=config(c['dataset'],c['model'],c['method'],c['seed'])
            expected=checkpoint_config(expected,c['code_hash'])
            if c!=expected or saved['result']['status'] not in ('complete','unstable'):
                continue
            rows.setdefault((c['dataset'],c['model'],c['method'],c['seed']),
                            {**c,**saved['result'],'source':str(path)})
    return list(rows.values())


def parameter_counts():
    model = protocol.SCFF().eval()
    backbone = sum(p.numel() for p in model.parameters())
    width = model.features(torch.zeros(2, 1, 28, 28)).shape[1]
    head = (width + 1) * 10
    return [dict(dataset=dataset, model='mlp', backbone=backbone,
                 supervised_head=head, total=backbone+head,
                 legacy_ffzero_optimized=backbone)
            for dataset in ('MNIST', 'FashionMNIST')]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets',nargs='+',choices=['MNIST','FashionMNIST'],default=['MNIST','FashionMNIST'])
    parser.add_argument('--models',nargs='+',choices=['mlp'],default=['mlp'])
    parser.add_argument('--methods',nargs='+',choices=['scff_ad','scff_dd'],default=['scff_ad','scff_dd'])
    parser.add_argument('--seeds',nargs='+',type=int,default=list(range(5)))
    parser.add_argument('--device',default='cuda:1')
    parser.add_argument('--num-workers',type=int,default=4)
    parser.add_argument('--data-root',type=Path,default=ROOT/'datasets')
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--status',action='store_true')
    parser.add_argument('--plot-only',action='store_true')
    parser.add_argument('--retry-unstable',action='store_true')
    parser.add_argument('--parameter-counts',action='store_true',help='Print backbone and additional classifier counts; no training')
    args=parser.parse_args()
    if min(args.seeds)<0 or args.num_workers<0:
        parser.error('Seeds and number of workers must be nonnegative')
    if args.parameter_counts:
        for row in parameter_counts():
            print(row)
        return
    if args.plot_only:
        from plot_comparison import OUTPUT, plot
        plot(args.datasets, args.models, args.seeds, OUTPUT/'scff.png')
        return
    folder=ROOT/'results/experiments/scff'/signature()
    missing=completed=unstable=0
    for dataset,model,method,seed in itertools.product(args.datasets,args.models,args.methods,args.seeds):
        c=config(dataset,model,method,seed)
        path=folder/f'{dataset}_{model}_{method}_seed{seed}.pt'
        candidates=[path]+[ROOT/'results/experiments/scff'/code/path.name
                           for code in COMPATIBLE_SIGNATURES]
        existing=next((candidate for candidate in candidates if candidate.exists()),None)
        if existing is not None:
            saved=torch.load(existing,map_location='cpu',weights_only=True)
            saved_code=saved['config'].get('code_hash')
            if saved_code not in (signature(), *COMPATIBLE_SIGNATURES):
                raise ValueError(f'Unknown checkpoint code signature: {existing}')
            expected=checkpoint_config(c,saved_code)
            if saved['config']!=expected:
                raise ValueError(f'Configuration mismatch: {existing}')
            if saved['result']['status']=='complete':
                completed+=1;print('COMPLETE:',existing.name);continue
            unstable+=1
            if not args.retry_unstable:
                print('UNSTABLE:',existing.name);continue
        missing+=1
        if args.status:
            print('MISSING:',path.name);continue
        print('RUN:',path.name,flush=True)
        try:
            saved=protocol.train(c,args)
        except FloatingPointError as exc:
            saved=dict(config=c,result=dict(status='unstable',test_accuracy_percent=None,error=str(exc)))
            print('UNSTABLE:',path.name,str(exc),flush=True)
        folder.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix('.tmp')
        torch.save(saved,temporary);temporary.replace(path)
        print('SAVED:',path,flush=True)
    print(f'Previously complete: {completed}; previously unstable: {unstable}; pending/attempted: {missing}')


if __name__=='__main__':
    main()
