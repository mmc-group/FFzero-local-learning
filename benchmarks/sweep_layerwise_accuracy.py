#!/usr/bin/env python3
"""FF+AD / FF+DD individual-layer test accuracy at fixed model depth."""
import argparse
import ast
import csv
import hashlib
import itertools
import math
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))


def code_hash():
    h=hashlib.sha256()
    for path in [Path(__file__),HERE/'training_harness.py',HERE/'train_one_classification.py',
                 ROOT/'core/core.py',ROOT/'core/solver.py',ROOT/'core/voting.py',ROOT/'core/data_loader.py']:
        if path==Path(__file__):
            source=path.read_text()
            for node in ast.parse(source).body:
                if isinstance(node,ast.FunctionDef) and node.name not in ('plot','code_hash'):
                    h.update(ast.get_source_segment(source,node).encode())
        else:h.update(path.read_bytes())
    return h.hexdigest()[:16]


def options_for(args,dataset,model,solver,seed):
    from train_one_classification import build_options
    options=build_options(argparse.Namespace(dataset=dataset,model=model,solver=solver,seed=seed,
        width=args.width if model=='mlp' else args.channels,depth=args.depth if model=='mlp' else 2,
        epochs=args.epochs,batch_size=256,learning_rate=.001,epsilon=.001,directions=1,
        train_size=60000,device=args.device,num_workers=args.num_workers))
    options['save_artifacts']=False
    return options


def valid_accuracy(values,count):
    return (len(values)==count and all(math.isfinite(float(x)) and 0<=float(x)<=100 for x in values))


def recover_history(options):
    """Reuse original independent-reference MLP runs only, not dimension ablations."""
    if options['model']!='mlp' or options['solver']!='ff_ad' or options['dataset']!='MNIST':return None
    import torch
    matches=[]
    for path in sorted((ROOT/'results/experiments/mnist_shared_simplex').glob('*_independent.pt')):
        saved=torch.load(path,map_location='cpu',weights_only=True)
        opt=saved['options']
        fields=('dataset','model','solver','seed','epochs','batch_size','lr','eps','num_directions',
                'train_size','paper_legacy','mlp_ref_dim','mlp_dropout','training_code_sha256')
        if saved.get('mode')!='independent' or any(opt.get(k)!=options.get(k) for k in fields):continue
        accuracy=saved['captured']['layer_accuracy']
        if valid_accuracy(accuracy,len(options['mlp_ref_dim'])):
            matches.append(dict(layer_accuracy=list(map(float,accuracy)),
                                vote_accuracy=float(saved['captured']['accuracy']),source=str(path)))
    if matches and any(m['layer_accuracy']!=matches[0]['layer_accuracy'] for m in matches):
        raise ValueError('Conflicting saved layerwise histories')
    return matches[0] if matches else None


def train_one(options,path,key,code):
    import torch
    import training_harness
    original=training_harness.solver
    checkpoint={}
    def capture(train_loader,test_loader,opt):
        result=original(train_loader,test_loader,opt)
        model=result[0]
        checkpoint['state_dict']={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        checkpoint['references']=[([r.detach().cpu().clone() for r in l.ref] if isinstance(l.ref,list)
                                  else l.ref.detach().cpu().clone()) for l in model.layers]
        # Original CNN mappings are a plain list and absent from state_dict.
        checkpoint['mappings']=[[{k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
                                 for m in layer.mapping] for layer in model.layers if hasattr(layer,'mapping')]
        checkpoint['options']={k:(sorted(v) if isinstance(v,set) else v) for k,v in opt.items() if k not in ('ref','logger')}
        return result
    training_harness.solver=capture
    try:
        result=training_harness.main(options)
    finally:
        training_harness.solver=original
    history=result['test_accuracy_all'][0]
    count=(len(options['mlp_ref_dim']) if options['model']=='mlp'
           else len(options['cnn_ref_dim'])+len(options['cnn_fc_dim']))
    if len(history)!=count or any(len(v)!=options['epochs'] for v in history.values()):
        raise RuntimeError('Incomplete layer histories; nothing saved')
    values=[float(history[f'layer_{i}'][-1]) for i in range(count)]
    if not valid_accuracy(values,count):raise ValueError('Invalid test accuracy')
    record=dict(layer_accuracy=values,vote_accuracy=float(result['final_vote_accuracy_all'][0]),source=str(path))
    if code_hash()!=code:raise RuntimeError('Code changed during training; restart command')
    checkpoint.update(key=key,code_hash=code,status='complete',result=record)
    temporary=path.with_suffix('.tmp.pt')
    torch.save(checkpoint,temporary);temporary.replace(path)
    return record


def save_csv(path,records):
    rows=[]
    for key,record in records.items():
        dataset,model,solver,seed=key
        for index,value in enumerate(record['layer_accuracy'],1):
            rows.append(dict(dataset=dataset,model=model,solver=solver,seed=seed,layer=index,
                             test_accuracy_percent=value,readout='individual_layer',test_size=10000,
                             source=record['source']))
    if not rows:return
    tmp=path.with_suffix('.tmp.csv')
    with tmp.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    tmp.replace(path)


def plot(records,args,path):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels=list(itertools.product(args.datasets,args.models))
    columns=min(2,len(panels));rows=(len(panels)+columns-1)//columns
    fig,axes=plt.subplots(rows,columns,figsize=(7*columns,5*rows),squeeze=False)
    for ax,(dataset,model) in zip(axes.flat,panels):
        for solver,color,label in [('ff_ad','#0072B2','FF+AD'),('ff_dd','#009E73','FF+DD')]:
            values=np.asarray([records[dataset,model,solver,s]['layer_accuracy'] for s in args.seeds])
            positions=np.arange(1,values.shape[1]+1)
            ax.boxplot(values,positions=positions,widths=.35,manage_ticks=False,showfliers=False,
                       patch_artist=True,boxprops=dict(facecolor=color,edgecolor=color,alpha=.2),
                       medianprops=dict(color=color),whiskerprops=dict(color=color),capprops=dict(color=color))
            ax.plot(positions,np.median(values,axis=0),'o-',color=color,label=label)
            ax.scatter(np.tile(positions,len(values)),values.ravel(),color=color,s=15,alpha=.5)
        names=([f'Hidden {i}' for i in positions[:-1]] if model=='mlp' else
               ['Conv 1','Conv 2']+(['FC 1'] if len(positions)==4 else []))+['Output']
        ax.set_xticks(positions,names)
        shape=f'{args.depth} hidden layers × {args.width}' if model=='mlp' else f'2 conv layers × {args.channels} channels'
        ax.set_title(f'{dataset} · {model.upper()} · {shape}')
        ax.set_xlabel('Layer within the same trained network')
        ax.set_ylabel('Individual-layer test accuracy (%)')
        ax.grid(axis='y',alpha=.2);ax.legend()
    for ax in list(axes.flat)[len(panels):]:ax.set_visible(False)
    fig.suptitle(f'FF+AD / FF+DD · {len(args.seeds)} seeds · {args.epochs} epochs/layer\n'
                 '60,000 training / 10,000 test images · median lines and unshifted boxplots')
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(path,dpi=200);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',choices=['MNIST','FashionMNIST'],default=['MNIST','FashionMNIST'])
    p.add_argument('--models',nargs='+',choices=['mlp','cnn'],default=['mlp','cnn'])
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(5)))
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--width',type=int,default=50)
    p.add_argument('--depth',type=int,default=5)
    p.add_argument('--channels',type=int,default=12)
    p.add_argument('--device',default='cuda:1')
    p.add_argument('--num-workers',type=int,default=4)
    p.add_argument('--status',action='store_true')
    p.add_argument('--plot-only',action='store_true')
    p.add_argument('--output-dir',type=Path,default=ROOT/'results/experiments/ffzero_layerwise')
    args=p.parse_args()
    if args.width<10 or min(args.depth,args.channels,args.epochs)<1 or args.num_workers<0 or any(s<0 for s in args.seeds):p.error('Invalid size, epoch, worker or seed value')
    for name in ('datasets','models','seeds'):setattr(args,name,list(dict.fromkeys(getattr(args,name))))
    code=code_hash()
    output=args.output_dir/f'e{args.epochs}_w{args.width}_d{args.depth}_c{args.channels}_{code}'
    import torch
    records={};missing=[]
    for key in itertools.product(args.datasets,args.models,('ff_ad','ff_dd'),args.seeds):
        dataset,model,solver,seed=key
        options=options_for(args,*key)
        path=output/f'{dataset}_{model}_{solver}_seed{seed}.pt'
        if path.exists():
            saved=torch.load(path,map_location='cpu',weights_only=True)
            if saved.get('code_hash')!=code or tuple(saved.get('key',()))!=key or saved.get('status')!='complete':raise ValueError(f'Incompatible checkpoint {path}')
            record=saved['result']
        else:record=recover_history(options)
        if record is not None:records[key]=record
        else:missing.append((key,options,path))
    print(f'{len(records)} completed layer histories; {len(missing)} missing runs.',flush=True)
    if args.status:
        for key,_,_ in missing:print('Missing:',*key)
        return
    if missing and args.plot_only:raise SystemExit('Missing layer histories: no training started; complete the sweep first.')
    output.mkdir(parents=True,exist_ok=True)
    csv_path=output/'layerwise_accuracy.csv'
    save_csv(csv_path,records)
    for key,options,path in missing:
        print('RUN:',*key,flush=True)
        records[key]=train_one(options,path,key,code)
        save_csv(csv_path,records)
    tag='_'.join(args.datasets+args.models)+'_seeds'+'_'.join(map(str,args.seeds))
    destination=output/f'ffad_ffdd_layerwise_{tag}.png'
    plot(records,args,destination)
    print(f'Plot: {destination}\nCSV: {csv_path}')


if __name__=='__main__':main()
