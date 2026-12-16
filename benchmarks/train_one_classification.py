#!/usr/bin/env python3
"""Run one MLP or CNN classification configuration."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
import math
import re
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one paper-faithful FFzero classification experiment."
    )
    parser.add_argument("--dataset", choices=("MNIST", "FashionMNIST"), default="MNIST")
    parser.add_argument("--model", choices=("mlp", "cnn"), default="mlp")
    parser.add_argument("--solver", choices=("ff_dd", "ff_ad", "bp_dd", "bp_ad"), default="ff_dd")
    parser.add_argument("--width", type=int, default=100)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--epsilon", type=float, default=0.001)
    parser.add_argument("--directions", type=int, default=1)
    parser.add_argument("--train-size", type=int, choices=(60000,), default=60_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--summary-csv",
        type=Path,
        help="Append one completed run to this CSV file.",
        required=True,
    )
    return parser.parse_args()


def build_options(args: argparse.Namespace) -> dict[str, object]:
    if args.width <= 0 or args.depth <= 0:
        raise ValueError("width and depth must be positive")
    if args.model == "cnn" and args.depth != 2:
        raise ValueError("The classification benchmark uses exactly two CNN layers")

    options: dict[str, object] = {
        "seed": args.seed,
        "task": "classification",
        "dataset": args.dataset,
        "model": args.model,
        "downsample": False,
        "input_dim": 28,
        "solver": args.solver,
        "device": args.device,
        "num_runs": 1,
        "epochs": args.epochs,
        "kwargs": {
            "num_workers": args.num_workers,
            "pin_memory": args.device.startswith("cuda"),
        },
        "batch_size": args.batch_size,
        "num_classes": 10,
        "classes": set(range(10)),
        "num_directions": args.directions,
        "eps": args.epsilon,
        "lr": args.learning_rate,
        "train_size": args.train_size,
        # Select compatibility behavior inside the original core/solver.py;
        # this is not a separate solver or model implementation.
        "paper_legacy": True,
    }

    if args.model == "mlp":
        from sweep_classification import TRAINING_CODE_SHA256
        options.update(
            {
                "training_code_sha256": TRAINING_CODE_SHA256,
                "mlp_ref_dim": [args.width] * args.depth + [10],
                "mlp_dropout": [0.0] * (args.depth + 1),
            }
        )
        return options

    conv_dropout = 0.0 if args.dataset == "MNIST" else 0.1
    if args.dataset == "MNIST":
        fc_dims = [10]
        fc_dropout = [0.0]
    else:
        fc_dims = [100, 10]
        fc_dropout = [0.1, 0.0]
    options.update(
        {
            "cnn_padding": [2, 2],
            "cnn_dropout": [conv_dropout, conv_dropout],
            "cnn_kernel_size": [6, 6],
            "cnn_channels": [args.width, args.width],
            "cnn_kernel_stride": [1, 1],
            "cnn_pooling_size": [2, 2],
            "cnn_pooling_stride": [2, 2],
            "cnn_ref_dim": [10, 10],
            "cnn_fc_ref_dim": fc_dims.copy(),
            "cnn_fc_dim": fc_dims,
            "cnn_fc_dropout": fc_dropout,
        }
    )
    return options


def recover_completed_log(log_path: Path) -> dict | None:
    """Recover only exact logged configurations with every layer/epoch completed."""
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
        if 'args:' not in text:
            return None
        # pprint emits a literal dictionary before training (no tensors or logger yet).
        lines = text.split('args:', 1)[1].splitlines()
        options = None
        for end in range(1, min(len(lines), 200) + 1):
            try:
                options = ast.literal_eval('\n'.join(lines[:end]))
            except (ValueError, SyntaxError):
                continue
            break
        if not isinstance(options, dict):
            return None
        model = options['model']
        dims = options['mlp_ref_dim'][:-1] if model == 'mlp' else options['cnn_channels']
        if not dims or len(set(dims)) != 1:
            return None
        args = argparse.Namespace(dataset=options['dataset'], model=model, solver=options['solver'],
            width=dims[0], depth=len(dims), seed=options['seed'], epochs=options['epochs'],
            batch_size=options['batch_size'], learning_rate=options['lr'], epsilon=options['eps'],
            directions=options['num_directions'], train_size=options['train_size'],
            device=options['device'], num_workers=0)
        expected = build_options(args)
        from sweep_classification import compatible_training_hash
        if model == 'mlp' and not compatible_training_hash(options.get('training_code_sha256')):
            return None
        if any(options.get(k) != v for k, v in expected.items()
               if k not in ('kwargs', 'device', 'training_code_sha256')):
            return None
        layers = (args.depth + (1 if model == 'mlp' or args.dataset == 'MNIST' else 2)
                  if args.solver.startswith('ff') else 1)
        epochs = list(re.finditer(r'Epoch \[([0-9]+)/([0-9]+)\],\s+train acc:', text))
        counts = Counter((int(m[1]), int(m[2])) for m in epochs)
        if counts != Counter({(i, args.epochs): layers for i in range(args.epochs)}):
            return None
        medians = list(re.finditer(r'accuracy median:\s*[^,]+,\s*([0-9.eE+-]+)', text))
        if len(medians) != layers or medians[0].start() < epochs[-1].end():
            return None
        voting = list(re.finditer(r'majority voting -- train acc: [^,]+,\s*test acc: ([0-9.eE+-]+)', text))
        if args.solver.startswith('ff'):
            if len(voting) != layers or voting[-1].start() < epochs[-1].end():
                return None
            accuracy = float(voting[-1][1])
        else:
            accuracy = float(medians[-1][1])
        if not math.isfinite(accuracy) or not 0 <= accuracy <= 100:
            return None
        record = dict(status='complete', completed_epochs=args.epochs, dataset=args.dataset,
            model=model, solver=args.solver, width=args.width, depth=args.depth, seed=args.seed,
            epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
            dd_epsilon=args.epsilon, dd_directions=args.directions, train_size=args.train_size,
            test_size=10000, device=args.device, paper_legacy=True,
            test_accuracy_percent=accuracy, result_dir=str(log_path.parent.resolve()), recovered_from_log=True)
        if model == 'mlp':
            # Copy the provenance recorded before training; never stamp old logs.
            record['training_code_sha256'] = options['training_code_sha256']
        return record
    except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError):
        return None


def main() -> None:
    args = parse_args()
    from results_store import append_row
    from sweep_classification import TRAINING_CODE_SHA256
    output = args.summary_csv.resolve()
    options = build_options(args)
    options['save_artifacts'] = False
    from training_harness import main as train
    result = train(options)
    history = result['test_accuracy_all'][0]
    if not history or any(len(values) != args.epochs for values in history.values()):
        raise RuntimeError('Training did not complete all requested epochs; CSV not written')
    accuracy = (result['final_vote_accuracy_all'][0] if args.solver.startswith('ff')
                else history['layer_all'][-1])
    if accuracy is None or not math.isfinite(accuracy) or not 0 <= accuracy <= 100:
        raise RuntimeError('Invalid final accuracy; CSV not written')
    record = dict(dataset=args.dataset, model=args.model, solver=args.solver,
        width=args.width, depth=args.depth, seed=args.seed, epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.learning_rate,
        dd_epsilon=args.epsilon, dd_directions=args.directions, train_size=args.train_size,
        test_size=10000, device=args.device, paper_legacy=True,
        training_code_sha256=TRAINING_CODE_SHA256, status='complete',
        completed_epochs=args.epochs, test_accuracy_percent=float(accuracy))
    append_row(output, record)
    print(f'Appended completed run to {output}')


if __name__ == '__main__':
    main()
