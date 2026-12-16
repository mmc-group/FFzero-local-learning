"""Train the photonic network with fixed electro-optic settings and centred readout."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
METHODS=['bp_ad','bp_dd','ff_ad','ff_dd']


def collect_features(model,images,labels,refs,method,batch_size=256):
    """Direct model inference: all samples, no surrogate transfer matrices."""
    import numpy as np
    import tensorflow as tf
    from core.core_onn_hardware import optical_power
    from core.core_onn import majority_vote_tiebreak
    arrays=[[] for _ in model.all_layers];predictions=[]
    for start in range(0,len(images),batch_size):
        field=tf.constant(images[start:start+batch_size],dtype=tf.complex64)
        scores=[];last_current=None
        for j,layer in enumerate(model.all_layers):
            field=layer.forward_linear(field)
            fraction=model.config.tap_fraction if j<model.n_layers-1 else 1.
            current=model.detector.current(fraction*optical_power(field))
            feature=model.current_features(current)
            feature=tf.math.l2_normalize(feature,axis=1)
            arrays[j].append(feature.numpy())
            scores.append(tf.matmul(feature,refs[j],transpose_b=True))
            if j<model.n_layers-1:field=layer.nl(field)
            else:last_current=current
        if method.startswith('ff'):
            early=tf.stack([tf.argmax(s,axis=1,output_type=tf.int32) for s in scores[:-1]],axis=1)
            pred=majority_vote_tiebreak(early,scores[-1])
        else:
            logits=tf.math.log(tf.maximum(last_current[:,:model.n_classes],model.config.log_current_floor_a))
            pred=tf.argmax(logits,axis=1,output_type=tf.int32)
        predictions.append(pred.numpy())
    arrays=[np.concatenate(a) for a in arrays]
    local=[float(100*np.mean((f@refs[j].numpy().T).argmax(1)==labels)) for j,f in enumerate(arrays)]
    accuracy=float(100*np.mean(np.concatenate(predictions)==labels))
    return arrays,local,accuracy


def evaluate(model,images,labels,refs,method,batch_size=256):
    """Epoch-wise full-test evaluation using the same physics as training."""
    import numpy as np
    import tensorflow as tf
    from core.core_onn import majority_vote_tiebreak
    correct=0;layer_correct=np.zeros(model.n_layers,dtype=np.int64)
    for start in range(0,len(images),batch_size):
        x=tf.constant(images[start:start+batch_size]);y=labels[start:start+batch_size]
        if method.startswith('ff'):
            scores=[]
            for j in range(model.n_layers):
                f=tf.math.l2_normalize(model.forward_ff(x,j,training=False),axis=1)
                s=tf.matmul(f,refs[j],transpose_b=True);scores.append(s)
                layer_correct[j]+=int((tf.argmax(s,axis=1).numpy()==y).sum())
            early=tf.stack([tf.argmax(s,axis=1,output_type=tf.int32) for s in scores[:-1]],axis=1)
            pred=majority_vote_tiebreak(early,scores[-1])
        else:pred=tf.argmax(model.forward_bp(x,training=False),axis=1)
        correct+=int((pred.numpy()==y).sum())
    local=(100*layer_correct/len(images)).tolist() if method.startswith('ff') else []
    return float(100*correct/len(images)),local


def diagnostics(model,x,y):
    import numpy as np
    import tensorflow as tf
    with tf.GradientTape() as tape:
        logits=model.forward_bp(tf.constant(x),training=False)
        loss=tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(labels=tf.constant(y),logits=logits))
    variables=model.phase_variables();gradients=tape.gradient(loss,variables)
    details=[]
    for i,(v,g) in enumerate(zip(variables,gradients)):
        entry=dict(layer=i//3+1,parameter=['theta','phi','gamma'][i%3],connected=g is not None)
        if g is not None:
            a=g.numpy().astype(float)
            entry.update(norm=float(np.linalg.norm(a)),max_abs=float(np.abs(a).max()),finite=bool(np.isfinite(a).all()))
        details.append(entry)
    launched=np.sum(np.abs(x.astype(np.complex128))**2,axis=1)
    nonblack=launched>0
    launch_ok=bool(np.allclose(launched[nonblack],model.config.input_power_w,rtol=1e-5,atol=1e-12))
    zero_output=model(tf.zeros([1,model.n_ports],dtype=tf.complex64),training=False)
    dark_ok=bool(np.all(np.abs(zero_output.numpy())==0))
    if not launch_ok or not dark_ok:
        raise RuntimeError('Fixed launch-power or passive dark-input invariant failed')
    readout_checks=[]
    if model.feature_readout=='centered':
        for j in range(model.n_layers):
            feature=model.forward_ff(tf.constant(x),j,training=False).numpy()
            residual=float(np.abs(feature.mean(axis=1)).max())
            if residual > 1e-5*max(float(np.abs(feature).max()),1e-12):
                raise RuntimeError(f'Layer {j+1}: electronic channel centring failed')
            readout_checks.append(dict(layer=j+1,max_abs_channel_mean=residual))
    return dict(physical_checks={'fixed_input_power':launch_ok,'dark_input_stays_optically_dark':dark_ok},
                feature_readout=model.feature_readout,centered_readout_checks=readout_checks,
                power_budget=model.power_diagnostics(x),log_current_logits_std=float(tf.math.reduce_std(logits)),
                cross_entropy=float(loss),max_softmax_mean=float(tf.reduce_mean(tf.reduce_max(tf.nn.softmax(logits),axis=1))),
                gradients=details)


def run_status(run, args, hardware, method, extras):
    """Only reuse finished runs with matching training and readout settings."""
    from core.onn_hardware_config import HardwareConfig
    if not run.exists() or (run.is_dir() and not any(run.iterdir())):
        return 'missing'
    required = ('complete.json', 'settings.json', 'model.npz', 'history.csv',
                'features_before_after.npz', 'provenance.json')
    if not all((run / f).is_file() and (run / f).stat().st_size for f in required):
        return 'incomplete'
    try:
        done = json.loads((run / 'complete.json').read_text())
        saved = json.loads((run / 'settings.json').read_text())
        if not isinstance(done, dict) or not isinstance(saved, dict):
            return 'invalid'
        epochs = args.epochs * (args.n_layers if method.startswith('ff') else 1)
        if (done['method'] != method or done['epochs'] != epochs
                or not 0 <= float(done['test_accuracy_percent']) <= 100):
            return 'invalid'
        expected = dict(solver=method, seed=args.seed, input_size=args.input_size,
                        n_layers=args.n_layers, epochs=args.epochs, batch_size=args.batch_size,
                        lr=args.lr, eps=args.eps, num_directions=args.num_directions,
                        feature_readout=args.feature_readout)
        if any(saved.get(k) != v for k, v in expected.items()):
            return 'incompatible'
        if saved.get('start_layer_index', 0) != 0:
            return 'incompatible'
        if HardwareConfig(**saved['hardware']) != hardware:
            return 'incompatible'
        if saved.get('activation_calibration') or saved.get('prefix_reuse'):
            return 'incompatible'
        if saved.get('run_options', {}) != extras:
            return 'incompatible'
    except (ValueError, KeyError, TypeError, OSError):
        return 'invalid'
    return 'complete'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=METHODS+['all'],default='all')
    p.add_argument('--input-size',type=int,choices=[7,14,28],default=14)
    p.add_argument('--n-layers',type=int,default=3)
    p.add_argument('--epochs',type=int,default=100,help='Per layer for FF; end-to-end for BP')
    p.add_argument('--device',type=int,default=0);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--lr',type=float,default=.001);p.add_argument('--eps',type=float,default=.001)
    p.add_argument('--num-directions',type=int,default=1)
    p.add_argument('--feature-readout', choices=['centered'], default='centered')
    p.add_argument('--hardware-config',type=Path,help='JSON overrides for HardwareConfig (SI units)')
    p.add_argument('--output',type=Path,help='New experiment parent directory; method is appended')
    p.add_argument('--checkpoint-every',type=int,default=10)
    p.add_argument('--diagnose-only',action='store_true',help='Remote physical-power/gradient checks; no parameter updates')
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--plot-only', action='store_true')
    modes.add_argument('--status', action='store_true', help='Check existing runs without training or plotting')
    args=p.parse_args()
    if args.diagnose_only and (args.status or args.plot_only or args.method == 'all'):
        p.error('--diagnose-only requires one method and cannot be combined with --status or --plot-only')
    if min(args.n_layers,args.epochs,args.batch_size,args.num_directions,args.checkpoint_every)<1:p.error('Counts must be positive')
    from core.onn_hardware_config import HardwareConfig
    overrides=json.loads(args.hardware_config.read_text()) if args.hardware_config else {}
    cfg=HardwareConfig(**overrides)
    base=(args.output or ROOT/f'results/onn_hardware_{args.input_size}x{args.input_size}_l{args.n_layers}_e{args.epochs}_seed{args.seed}_centered_readout_v2').resolve()
    if args.plot_only:
        # Deferred: training must not require matplotlib, as it did not
        # when this figure was a subprocess outside the repository.
        from core.plotting import onn_benchmark_main
        onn_benchmark_main(['--output',str(base)]);return
    extras = {'protocol': 'phase_groups_v2'}
    if not args.diagnose_only:
        methods = METHODS if args.method == 'all' else [args.method]
        states = {m: run_status(base/m, args, cfg, m, extras) for m in methods}
        for method, state in states.items():
            print(f'{method}: {state} ({base/method})', flush=True)
        if args.status:
            return
        if any(state not in ('complete', 'missing') for state in states.values()):
            raise SystemExit('Existing results cannot be reused. Choose a new --output directory.')
        if all(state == 'complete' for state in states.values()):
            print('Skipping completed training. Use --plot-only to redraw figures.')
            return
    if args.method=='all':
        base.mkdir(parents=True,exist_ok=True)
        for method in METHODS:
            if states[method] == "complete":
                continue
            # Preserve all user options while changing only the method value.
            cmd=sys.argv[1:].copy();i=cmd.index('--method') if '--method' in cmd else -1
            if i>=0:cmd[i+1]=method
            else:cmd=['--method',method]+[v for v in cmd if not v.startswith('--method=')]
            with (base/f'{method}.log').open('a',buffering=1) as log:
                print('Running',method,'; log',log.name,flush=True)
                subprocess.run([sys.executable,'-u',str(Path(__file__).resolve())]+cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        # Deferred: training must not require matplotlib, as it did not
        # when this figure was a subprocess outside the repository.
        from core.plotting import onn_benchmark_main
        onn_benchmark_main(['--output',str(base),'--curves-only'])
        return
    from onn_cuda_env import prepare_cuda_environment
    prepare_cuda_environment()
    import numpy as np
    import tensorflow as tf
    from core.core_onn_hardware import HardwarePhotonicModel,encode_optical_fields
    from core.core_onn import load_data,save_model
    from main_onn import train_model
    from onn_downsample import downsample_mnist
    gpus=tf.config.list_physical_devices('GPU')
    if not gpus or args.device>=len(gpus):raise ValueError('GPU unavailable; run python onn/onn_cuda_env.py remotely')
    for gpu in gpus:tf.config.experimental.set_memory_growth(gpu,True)
    tf.keras.utils.set_random_seed(args.seed)
    run=base/args.method
    if not args.diagnose_only and run.exists() and any(run.iterdir()):raise FileExistsError(f'Refusing to overwrite {run}')
    xtr,ytr,xte,yte=load_data(crop_size=28,n_classes=10)
    xtr=encode_optical_fields(downsample_mnist(xtr,args.input_size),cfg)
    xte=encode_optical_fields(downsample_mnist(xte,args.input_size),cfg)
    assert len(xtr)==60000 and len(xte)==10000
    labels=yte.argmax(1);n=args.input_size**2
    with tf.device(f'/GPU:{args.device}'):
        model=HardwarePhotonicModel(n,n_classes=10,n_layers=args.n_layers,config=cfg,
                                   feature_readout=args.feature_readout)
        model(tf.zeros([1,n],dtype=tf.complex64),training=False)
        opt=dict(seed=args.seed,crop_size=args.input_size,input_size=args.input_size,n_ports=n,
                 solver=args.method,device=args.device,epochs=args.epochs,n_classes=10,n_layers=args.n_layers,
                 batch_size=args.batch_size,lr=args.lr,eps=args.eps,num_directions=args.num_directions,
                 model='HardwarePhotonicModel',bp_readout='log dark-subtracted photocurrent',
                 feature_readout=args.feature_readout,
                 prototype_geometry='zero-channel-sum regular simplex',
                 input_encoding='area-average pixel amplitudes; fixed total input optical power',hardware=cfg.to_dict())
        rng=np.random.RandomState(args.seed)
        from core.onn_centered_readout import centered_simplex_references
        refs=tf.constant(np.stack([centered_simplex_references(n,10,rng=rng)
                                   for _ in range(args.n_layers)]),dtype=tf.float32)
        opt['run_options'] = extras
        initial_diag=diagnostics(model,xtr[:128],ytr[:128])
        print(json.dumps(initial_diag,indent=2),flush=True)
        if args.diagnose_only:return
        if any(not g['connected'] or not g.get('finite',False) for g in initial_diag['gradients']):
            raise RuntimeError('Disconnected or nonfinite phase gradients; diagnostic printed above')
        run.mkdir(parents=True,exist_ok=True)
        (run/'settings.json').write_text(json.dumps(opt,indent=2));(run/'diagnostics_before.json').write_text(json.dumps(initial_diag,indent=2))
        save_model(model,refs,str(run/'initial_model.npz'))
        before,bacc,btest=collect_features(model,xte,labels,refs,args.method)
        np.savez_compressed(run/'features_before.npz',labels=labels,**{f'features_{j}':v for j,v in enumerate(before)})
        np.savez_compressed(run/'input_examples.npz',images=xte[:16].real.reshape(-1,args.input_size,args.input_size),labels=labels[:16])
        fields=['method','global_epoch','active_layer','layer_epoch','online_train_accuracy_percent','online_train_loss',
                'test_accuracy_percent','elapsed_seconds']+[f'test_layer_{j+1}_accuracy_percent' for j in range(args.n_layers)]
        counter=0;started=time.monotonic()
        with (run/'history.csv').open('w',newline='',buffering=1) as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            initial_test,local=evaluate(model,xte,labels,refs,args.method)
            row=dict(method=args.method,global_epoch=0,active_layer=0,layer_epoch=0,test_accuracy_percent=initial_test,elapsed_seconds=0)
            row.update({f'test_layer_{j+1}_accuracy_percent':v for j,v in enumerate(local)});writer.writerow(row);stream.flush()
            def callback(layer,epoch,accuracy,loss):
                nonlocal counter
                counter+=1
                score,local=evaluate(model,xte,labels,refs,args.method)
                row=dict(method=args.method,global_epoch=counter,active_layer=0 if layer is None else layer+1,layer_epoch=epoch,
                         online_train_accuracy_percent=100*accuracy,online_train_loss=loss,test_accuracy_percent=score,
                         elapsed_seconds=time.monotonic()-started)
                row.update({f'test_layer_{j+1}_accuracy_percent':v for j,v in enumerate(local)});writer.writerow(row);stream.flush()
                print(f'{args.method}: epoch {counter}, active layer {row["active_layer"]}, test {score:.2f}%',flush=True)
                if counter%args.checkpoint_every==0:save_model(model,refs,str(run/'latest_model.npz'))
            history,losses=train_model(model,xtr,ytr,opt,refs if args.method.startswith('ff') else None,epoch_callback=callback)
        save_model(model,refs,str(run/'model.npz'))
        (run/'training_history.json').write_text(json.dumps(dict(training_accuracy=history,training_loss=losses),indent=2))
        after,aacc,atest=collect_features(model,xte,labels,refs,args.method)
        final_diag=diagnostics(model,xtr[:128],ytr[:128]);(run/'diagnostics_after.json').write_text(json.dumps(final_diag,indent=2))
        arrays={'labels':labels}
        for j in range(args.n_layers):arrays.update({f'before_{j}':before[j],f'after_{j}':after[j],f'refs_{j}':refs[j].numpy()})
        np.savez_compressed(run/'features_before_after.npz',**arrays)
        from core.onn_centered_readout import feature_center_metrics
        centers={state:[feature_center_metrics(values[j],refs[j].numpy(),labels)
                        for j in range(args.n_layers)]
                 for state,values in [('before',before),('after',after)]}
        (run/'feature_center_metrics.json').write_text(json.dumps(centers,indent=2))
        meta=dict(initial_state='Actual saved hardware-model initialization',
                  test_size=10000,before_accuracy=bacc,after_accuracy=aacc,
                  test_accuracy_percent=atest,before_test_accuracy_percent=btest,hardware=cfg.to_dict(),
                  feature_readout=args.feature_readout,
                  feature_description='fixed-gain monitor currents; channel-centred before L2 normalization',
                  bp_prototypes_diagnostic_only=not args.method.startswith('ff'))
        (run/'provenance.json').write_text(json.dumps(meta,indent=2))
        (run/'complete.json').write_text(json.dumps(dict(method=args.method,test_accuracy_percent=atest,epochs=counter),indent=2))
    from core.plotting import onn_benchmark_main
    onn_benchmark_main(['--output',str(base),'--run-dir',str(run)])
    print('Saved independent hardware-model run:',run,flush=True)


if __name__=='__main__':main()
