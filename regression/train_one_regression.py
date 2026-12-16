#!/usr/bin/env python3
"""Run one FFzero regression configuration."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "benchmarks"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=("function1", "function2", "MNIST"), default="function1"
    )
    parser.add_argument("--model", choices=("mlp", "cnn"), default="mlp")
    parser.add_argument("--solver", choices=("ff_dd", "ff_ad", "bp_dd", "bp_ad"), required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument('--initialization', choices=('original', 'gaussian'), default='original')
    parser.add_argument('--init-std', type=float, default=0.01)
    parser.add_argument("--epsilon", type=float, default=0.001)
    parser.add_argument("--directions", type=int, default=1)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mnist-train-size", type=int, choices=(60000,), default=60000)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--cache-data", action="store_true", help="Cache deterministic MNIST transforms in RAM")
    parser.add_argument("--summary-csv", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from sweep_regression import TRAINING_CODE_SHA256
    output = args.summary_csv.resolve()
    if not math.isfinite(args.init_std) or args.init_std <= 0:
        raise ValueError('--init-std must be finite and positive')
    if args.width <= 0 or args.depth <= 0:
        raise ValueError("width and depth must be positive")
    if args.dataset.startswith("function") and args.model != "mlp":
        raise ValueError("Synthetic function regression uses an MLP")
    if args.model == "cnn" and (args.dataset != "MNIST" or args.depth != 2):
        raise ValueError("Figure 6(d) uses a two-layer CNN on MNIST")

    options = {
        "seed": args.seed,
        "task": "regression",
        "dataset": args.dataset,
        "model": args.model,
        "downsample": False,
        "input_dim": (
            2 if args.dataset == "function1" else 5 if args.dataset == "function2" else 28
        ),
        "solver": args.solver,
        "device": args.device,
        "num_runs": 1,
        "epochs": args.epochs,
        "kwargs": {
            "num_workers": args.num_workers,
            "pin_memory": args.device.startswith("cuda"),
        },
        "batch_size": args.batch_size,
        "num_classes": 1,
        "classes": {0},
        "num_directions": args.directions,
        "eps": args.epsilon,
        "lr": args.learning_rate,
        "paper_legacy": True,
        "initialization": args.initialization,
        "init_std": args.init_std if args.initialization == "gaussian" else None,
        "cache_regression_data": args.cache_data,
    }

    if args.dataset == "MNIST":
        options["train_size"] = args.mnist_train_size

    if args.model == "mlp":
        options.update(
            {
                "mlp_ref_dim": [args.width] * args.depth + [10],
                "mlp_dropout": [0.0] * (args.depth + 1),
            }
        )
    else:
        # Paper Figure 6(d) uses the same two-convolution architecture as
        # Figure 5(a). FF predicts the scalar through a 10-D prototype;
        # end-to-end BP uses its native scalar output.
        options.update(
            {
                "cnn_padding": [2, 2],
                "cnn_dropout": [0.0, 0.0],
                "cnn_kernel_size": [6, 6],
                "cnn_channels": [args.width, args.width],
                "cnn_kernel_stride": [1, 1],
                "cnn_pooling_size": [2, 2],
                "cnn_pooling_stride": [2, 2],
                "cnn_ref_dim": [10, 10],
                "cnn_fc_ref_dim": [10],
                "cnn_fc_dim": [10] if args.solver.startswith("ff") else [1],
                "cnn_fc_dropout": [0.0],
            }
        )

    from training_harness import main as train

    options['save_artifacts'] = False
    result = train(options)
    history = result['test_accuracy_all'][0]
    if not history or any(len(values) != args.epochs for values in history.values()):
        raise RuntimeError('Training did not complete all requested epochs; CSV not written')
    final_layer = ('layer_all' if 'layer_all' in history else
                   max(history, key=lambda key: int(key.rsplit('_', 1)[1])))
    final_r2 = float(history[final_layer][-1])

    if not math.isfinite(final_r2):
        raise RuntimeError("Non-finite final R2; run is not marked complete")

    record = {
        "cache_regression_data": args.cache_data,
        "training_code_sha256": TRAINING_CODE_SHA256,
        "status": "complete",
        "completed_epochs": args.epochs,
        "dataset": args.dataset,
        "model": args.model,
        "solver": args.solver,
        "width": args.width,
        "depth": args.depth,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "dd_epsilon": args.epsilon,
        "dd_directions": args.directions,
        "train_size": 10_000 if args.dataset.startswith("function") else args.mnist_train_size,
        "test_size": 2_000 if args.dataset.startswith("function") else 10_000,
        "device": args.device,
        "paper_legacy": True,
        "initialization": args.initialization,
        "init_std": args.init_std if args.initialization == "gaussian" else None,
        "test_r2": final_r2,
    }
    from results_store import append_row
    append_row(output, record)
    print(f'Appended completed run to {output}')


if __name__ == "__main__":
    main()
