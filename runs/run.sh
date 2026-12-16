#!/usr/bin/env bash
# Launch the paper examples from any working directory.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() {
    cat <<'HELP'
Usage: bash runs/run.sh <experiment> [options]

Single experiments (--method bp_ad|bp_dd|ff_ad|ff_dd, default ff_dd):
  mlp          MNIST classification
  cnn          Fashion-MNIST classification
  regression   First synthetic function
  resnet       ResNet5 on Fashion-MNIST
  transformer  Transformer on Fashion-MNIST
  onn          Optical network on MNIST

Comparison on MNIST:
  comparison --baseline hinton|scff|cwcomp|distance_forward|ffcnn --method ad|dd|both
  Defaults: hinton, both. CwComp and FF-CNN use a CNN. The others default to an MLP.

Full workflow:
  all          Digital experiments followed by all four optical methods
  all --status Check progress without training

Additional sweeps: classification, regression-sweep, extensions, grouped.
With no arguments, run the digital workflow. Use --status to check it.
Use bash runs/run.sh <experiment> --help for the underlying script's options.
HELP
}

experiment="${1:-}"
if (( $# )); then shift; fi
# Translate the common method option while preserving other runner arguments.
method=ff_dd
baseline=hinton
case "$experiment" in
    mlp|cnn|regression|regression-one|resnet|transformer|comparison)
        if [[ "$experiment" == comparison ]]; then method=both; fi
        remaining=$#
        while (( remaining > 0 )); do
            case "$1" in
                --baseline|--baseline=*)
                    if [[ "$experiment" != comparison ]]; then usage >&2; exit 2; fi
                    if [[ "$1" == --baseline ]]; then
                        if (( remaining < 2 )); then usage >&2; exit 2; fi
                        baseline=$2
                        shift
                        remaining=$((remaining - 1))
                    else
                        baseline=${1#*=}
                    fi
                    ;;
                --method)
                    if (( remaining < 2 )); then usage >&2; exit 2; fi
                    method=$2
                    shift
                    remaining=$((remaining - 1))
                    ;;
                --method=*) method=${1#*=} ;;
                *) set -- "$@" "$1" ;;
            esac
            shift
            remaining=$((remaining - 1))
        done
        if [[ "$experiment" == comparison ]]; then
            case "$method" in ad|dd|both) ;; *) usage >&2; exit 2 ;; esac
        else
            case "$method" in bp_ad|bp_dd|ff_ad|ff_dd) ;; *) usage >&2; exit 2 ;; esac
        fi
        ;;
esac
case "$experiment" in
    -h|--help) usage; exit 0 ;;
    ''|--status|all)
        if [[ "$experiment" == all ]]; then
            case "${1:-}" in
                -h|--help) usage; exit 0 ;;
                ''|--status) if (( $# > 1 )); then usage >&2; exit 2; fi ;;
                *) usage >&2; exit 2 ;;
            esac
        else
            if (( $# )); then usage >&2; exit 2; fi
            if [[ "$experiment" == --status ]]; then set -- --status; fi
        fi
        export GPU_A="${GPU_A:-cuda:0}" GPU_B="${GPU_B:-cuda:0}" GPU_C="${GPU_C:-cuda:0}"
        bash runs/rerun_everything.sh "$@"
        if [[ "$experiment" != all ]]; then exit 0; fi
        script=onn/train_onn_hardware.py
        set -- --method all "$@"
        ;;
    mlp)
        script=benchmarks/train_one_classification.py
        set -- --solver "$method" --model mlp --dataset MNIST --width 50 --depth 5 --summary-csv results/mlp.csv "$@"
        ;;
    cnn)
        script=benchmarks/train_one_classification.py
        set -- --solver "$method" --model cnn --dataset FashionMNIST --width 16 --depth 2 --summary-csv results/cnn.csv "$@"
        ;;
    regression|regression-one)
        script=regression/train_one_regression.py
        set -- --dataset function1 --solver "$method" --width 50 --seed 0 --summary-csv results/regression.csv "$@"
        ;;
    resnet)
        script=extensions/sweep_resnet_transformer.py
        set -- --architectures resnet5 --solvers "$method" --seeds 0 "$@"
        ;;
    transformer)
        if [[ "$method" == ff_dd ]]; then
            script=extensions/sweep_transformer_grouped_dd.py
            set -- --seeds 0 "$@"
        else
            script=extensions/sweep_resnet_transformer.py
            set -- --architectures transformer --solvers "$method" --seeds 0 "$@"
        fi
        ;;
    onn)
        script=onn/train_onn_hardware.py
        # The all-method runner forwards this argument to each child process.
        method=ff_dd
        for arg in "$@"; do
            case "$arg" in --method|--method=*) method=''; break ;; esac
        done
        if [[ -n "$method" ]]; then set -- --method "$method" "$@"; fi
        ;;
    comparison)
        case "$baseline" in
            hinton)           script=comparison/benchmark_hinton_ff.py ;;
            scff)             script=comparison/benchmark_scff.py ;;
            cwcomp)           script=comparison/benchmark_cwcomp.py ;;
            distance_forward) script=comparison/benchmark_distance_forward.py ;;
            ffcnn)            script=cnn/sweep_cnn_spatial_label_ff.py ;;
            *) echo "Unknown comparison baseline: $baseline" >&2; usage >&2; exit 2 ;;
        esac
        case "$baseline" in
            hinton|scff|distance_forward) set -- --models mlp "$@" ;;
        esac
        if [[ "$baseline" != hinton && "$method" != both ]]; then
            set -- --methods "${baseline}_${method}" "$@"
        fi
        set -- --datasets MNIST --seeds 0 --device cuda:0 "$@"
        ;;
    classification)   script=benchmarks/sweep_classification.py ;;
    regression-sweep) script=regression/sweep_regression.py ;;
    extensions)       script=extensions/sweep_resnet_transformer.py ;;
    grouped)          script=extensions/sweep_transformer_grouped_dd.py ;;
    *) usage >&2; exit 2 ;;
esac
python_bin="${PYTHON_BIN:-$(command -v python3 || command -v python || true)}"
if [[ -z "$python_bin" ]]; then
    echo "Activate the ffzero environment or set PYTHON_BIN." >&2
    exit 1
fi
if [[ "$experiment" == comparison && "$baseline" == hinton ]]; then
    if [[ "$method" != dd ]]; then
        echo "Hinton's Forward-Forward (AD)"
        "$python_bin" -u "$script" "$@"
        if [[ "$method" == ad ]]; then exit 0; fi
    fi
    echo "Hinton's Forward-Forward (DD)"
    script=comparison/benchmark_hinton_ff_dd.py
fi
exec "$python_bin" -u "$script" "$@"
