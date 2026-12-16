"""Collect the paper's trained baselines and draw the classification comparison."""
import argparse
import csv
import math
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT/'benchmarks', ROOT/'cnn', ROOT/'comparison'):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

OUTPUT = ROOT / 'results/experiments/comparison'


def plot(datasets, models, seeds, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    combinations = [(d, m) for m in models for d in datasets]
    required = set(seeds)
    methods = ('bp_ad', 'hinton_ff', 'ffcnn_ad', 'scff_ad',
               'distance_forward_ad', 'cwcomp_ad', 'ff_ad', 'bp_dd',
               'hinton_ff_dd', 'ffcnn_dd', 'scff_dd',
               'distance_forward_dd', 'cwcomp_dd', 'ff_dd')
    labels = ('BP+AD', 'Hinton FF\nAD', 'FF-CNN\nAD', 'SCFF\nAD',
              'DF-O\nAD', 'CwC\nAD', 'FF+AD', 'BP+DD', 'Hinton FF\nDD',
              'FF-CNN\nDD', 'SCFF+DD', 'DF-O\nDD',
              'CwC\nDD', 'FF+DD\n(FFzero)')
    colors = ('#E69F00', '#CC79A7', '#A65628', '#9467BD', '#17BECF',
              '#2CA02C', '#1F77B4', '#FF7F0E', '#8C564B', '#5E3C99', '#7F7F7F',
              '#BC5090', '#6B7280', '#D62728')
    comparison = []
    from sweep_classification import (
        TRAINING_CODE_SHA256, DETERMINISTIC_MLP_DD_HASHES)
    sources = sorted((ROOT/'results/experiments').glob('figure[45]*/runs.csv'))
    found = {}
    found_revision = {}
    for source in sources:
        with source.open(newline='') as stream:
            for row in csv.DictReader(stream):
                try:
                    dataset, model, method = row['dataset'], row['model'], row['solver']
                    if (dataset, model) not in combinations or method not in ('ff_ad','ff_dd','bp_ad','bp_dd'):
                        continue
                    directions = int(row['dd_directions'])
                    if directions != 1:
                        continue
                    deterministic_mlp_dd = (model == 'mlp' and method.endswith('_dd')
                                            and row.get('training_code_sha256') in DETERMINISTIC_MLP_DD_HASHES)
                    if (method.startswith('ff_') or method.endswith('_dd')) and row.get('training_code_sha256') != TRAINING_CODE_SHA256:
                        if method != 'bp_dd' or not deterministic_mlp_dd:
                            continue
                    width = 50 if model == 'mlp' else 12
                    depth = 5 if model=='mlp' else 2
                    if (int(row['width']) != int(width) or int(row['depth']) != int(depth)
                            or int(row['seed']) not in required or row['status']!='complete'
                            or int(row['epochs'])!=100 or int(row['completed_epochs'])!=100
                            or int(row['train_size'])!=60000 or int(row['test_size'])!=10000
                            or int(row['batch_size'])!=256 or float(row['learning_rate'])!=.001
                            or float(row['dd_epsilon'])!=.001
                            or row['paper_legacy'].lower()!='true'):
                        continue
                    accuracy = float(row['test_accuracy_percent'])
                    if not math.isfinite(accuracy) or not 0<=accuracy<=100:
                        continue
                    key = (dataset,model,method,int(row['seed']))
                    revision = int(row.get('training_code_sha256') == TRAINING_CODE_SHA256)
                    if key in found:
                        if revision < found_revision[key]:
                            continue
                        if (revision == found_revision[key]
                                and abs(found[key]['test_accuracy_percent']-accuracy)>1e-6):
                            raise RuntimeError(f'Conflicting FFzero results for {key}; select a source explicitly')
                    found[key] = dict(dataset=dataset,model=model,method=method,seed=int(row['seed']),
                                      test_accuracy_percent=accuracy,
                                      prediction_rule='majority_vote' if method.startswith('ff') else 'output',source=str(source))
                    found_revision[key] = revision
                except (KeyError,ValueError,TypeError):
                    continue
    # The FashionMNIST classification sweep skips 12 channels.
    # Reuse compatible saved layerwise runs, including their final vote score.
    from sweep_layerwise_accuracy import code_hash as layerwise_hash, options_for
    code = layerwise_hash()
    for path in sorted((ROOT/'results/experiments/ffzero_layerwise').glob(f'e100_w50_d5_c12_{code}/*.pt')):
        saved = torch.load(path, map_location='cpu', weights_only=True)
        code = path.parent.name.rsplit('_', 1)[-1]
        if saved.get('status') != 'complete' or saved.get('code_hash') != code:
            continue
        dataset, model, method, seed = saved['key']
        key = (dataset, model, method, seed)
        if key in found or (dataset, model) not in combinations:
            continue
        if seed not in required:
            continue
        expected = options_for(argparse.Namespace(width=50, channels=12, depth=5,
            epochs=100, device='cpu', num_workers=0), dataset, model, method, seed)
        fields = ('dataset','model','solver','seed','epochs','batch_size','lr','eps',
                  'num_directions','train_size','paper_legacy','training_code_sha256',
                  'mlp_ref_dim','cnn_ref_dim','cnn_fc_dim')
        if any(saved['options'].get(k) != expected.get(k) for k in fields):
            continue
        accuracy = float(saved['result']['vote_accuracy'])
        if not math.isfinite(accuracy) or not 0 <= accuracy <= 100:
            raise ValueError(f'Invalid saved vote accuracy: {path}')
        found[key] = dict(dataset=dataset, model=model, method=method, seed=seed,
            test_accuracy_percent=accuracy, prediction_rule='majority_vote', source=str(path))
    comparison.extend(found.values())
    from benchmark_hinton_ff import benchmark_rows as hinton_rows
    from benchmark_hinton_ff_dd import benchmark_rows as hinton_dd_rows
    from benchmark_scff import benchmark_rows as scff_rows
    from benchmark_cwcomp import benchmark_rows as cwcomp_rows
    from benchmark_distance_forward import benchmark_rows as distance_forward_rows
    from sweep_cnn_spatial_label_ff import benchmark_rows as ffcnn_rows
    for row in (hinton_rows()+hinton_dd_rows()+scff_rows()
                +cwcomp_rows()+distance_forward_rows()+ffcnn_rows()):
        if (int(row['train_size']) != 60000 or int(row['test_size']) != 10000
                or ('learning_rate' in row and float(row['learning_rate']) != .001)
                or (row['method'].startswith('scff') and
                    (int(row['epochs']) != 100 or int(row['readout_epochs']) != 100
                     or any(int(stage['epochs']) != 100 or float(stage['lr']) != .001
                            or float(stage['gamma']) != 1. for stage in row['stages'])))
                or (row['method'].startswith('hinton') and int(row['epochs']) != 100)
                or (row['method'].startswith('hinton') and float(row['auxiliary_lr']) != .001)
                or (row['method'].startswith(('cwcomp','distance_forward')) and
                    int(row['epochs_per_stage'] if row['method'].startswith('cwcomp')
                        else row['epochs_per_pair']) != 100)
                or (row['method'].startswith('ffcnn') and
                    (int(row['epochs_per_stage']) != 100 or int(row['batch_size']) != 256
                     or (row['method'].endswith('_dd') and
                         (int(row['directions']) != 1 or float(row['epsilon']) != .001))))):
            continue
        if (row['dataset'], row['model']) not in combinations or row['seed'] not in required:
            continue
        comparison.append(dict(dataset=row['dataset'],model=row['model'],method=row['method'],
            seed=row['seed'],test_accuracy_percent=row['test_accuracy_percent'],
            prediction_rule=row.get('readout','final_supervised_layer'),source=row['source']))
    if not comparison:
        raise FileNotFoundError('No matching results. Run classification and comparison experiments first.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = len(combinations)
    fig, axes = plt.subplots(rows, 1, figsize=(9, 3.2*rows), squeeze=False)
    for panel_index, (ax, (dataset, model)) in enumerate(zip(axes.flat, combinations)):
        panel = [(method, label, color) for method, label, color in zip(methods, labels, colors)
                 if ((model == 'cnn' and not method.startswith(('scff', 'hinton_ff')))
                     or (model != 'cnn' and not method.startswith(('cwcomp', 'ffcnn'))))]
        panel_methods, panel_labels, panel_colors = map(list, zip(*panel))
        ad_count = panel_methods.index('bp_dd')
        for index, (method,color) in enumerate(zip(panel_methods,panel_colors),1):
            if method == 'ff_dd':
                ax.axvspan(index-.45, index+.45, color=color, alpha=.10, zorder=0)
            group = [r for r in comparison if r['method']==method and r['dataset']==dataset and r['model']==model]
            available = {int(r['seed']) for r in group}
            if not group:
                ax.text(index,.05,'Runs\nunavailable',transform=ax.get_xaxis_transform(),
                        ha='center',fontsize=8,color='gray')
                continue
            if len(available) != len(group) or not available <= required:
                raise ValueError(f'Duplicate or unexpected seeds for {dataset} {model} {method}')
            values = [r['test_accuracy_percent'] for r in group if r['test_accuracy_percent'] is not None]
            failed=len(group)-len(values)
            if available != required or failed:
                status = f'{len(available)}/{len(required)} seeds' if available != required else ''
                if failed:
                    status += ('; ' if status else '') + f'{failed}/{len(group)} unstable'
                ax.text(index,.05,status,transform=ax.get_xaxis_transform(),ha='center',
                        fontsize=8,color='crimson' if failed else 'gray')
            if not values:continue
            if available == required:
                ax.boxplot([values],positions=[index],widths=.5,showfliers=False,patch_artist=True,
                           manage_ticks=False,boxprops=dict(facecolor=color,alpha=.25),
                           medianprops=dict(color=color,linewidth=2))
            else:
                ax.plot([index-.2,index+.2],[float(torch.tensor(values).median())]*2,
                        color=color,linewidth=2)
            ax.scatter([index]*len(values),values,s=24,color=color)
        ax.set_title(f'({chr(97 + panel_index)}) {model.upper()} for {dataset}',
                     fontsize=14, fontweight='bold')
        ax.set_xticks(range(1,len(panel_methods)+1),panel_labels)
        ax.tick_params(axis='x',labelsize=10)
        ax.tick_params(axis='y',labelsize=11)
        for tick, method, color in zip(ax.get_xticklabels(), panel_methods, panel_colors):
            if method == 'ff_dd':
                tick.set_fontweight('bold')
                tick.set_color(color)
        ax.set_xlim(.5,len(panel_methods)+.5)
        ax.axvline(ad_count+.5, color='gray', linestyle='--', linewidth=1)
        method_count = len(panel_methods)
        ax.text(ad_count / (2 * method_count), .98, 'AD-based training', transform=ax.transAxes,
                ha='center', va='top', fontsize=12)
        ax.text((ad_count + method_count) / (2 * method_count), .98,
                'AD-free training', transform=ax.transAxes,
                ha='center', va='top', fontsize=12)
        ax.margins(y=.18)
        ax.set_ylabel('Test accuracy (%)', fontsize=12)
        ax.grid(axis='y',alpha=.2)
    for ax in list(axes.flat)[len(combinations):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(destination,dpi=300)
    fig.savefig(destination.with_suffix('.pdf'))
    plt.close(fig)
    with destination.with_suffix('.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(comparison[0]))
        writer.writeheader();writer.writerows(comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=['MNIST','FashionMNIST'], default=['MNIST','FashionMNIST'])
    parser.add_argument('--models', nargs='+', choices=['mlp','cnn'], default=['mlp','cnn'])
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if min(args.seeds) < 0:
        parser.error('Seeds must be nonnegative')
    datasets = list(dict.fromkeys(args.datasets))
    models = list(dict.fromkeys(args.models))
    seeds = sorted(set(args.seeds))
    tag = '_'.join(datasets + models) + '_seeds' + '_'.join(map(str, seeds))
    destination = args.output_dir / f'accuracy_{tag}.png'
    plot(datasets, models, seeds, destination)
    print(f'Saved comparison CSV, PDF and PNG in {destination.parent}')


if __name__ == '__main__':
    main()
