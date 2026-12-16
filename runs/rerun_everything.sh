#!/usr/bin/env bash
# Run the digital experiments in dependency order.
#
#   bash runs/rerun_everything.sh --status     # list what is missing, train nothing
#   bash runs/rerun_everything.sh              # run it
#
# Run from the repository root. Scripts put the sibling folders on sys.path
# themselves, so no PYTHONPATH is needed. Stages must run in this order: a
# later stage reads what an earlier one writes. Each runner skips work that is
# already complete, so the script is safe to re-enter after an interruption.
#
# Device flags are not uniform: the digital runners take a torch string
# (cuda:0), the ONN runners take an integer (0), because they drive
# TensorFlow. Override GPU_A, GPU_B and GPU_C in the environment.
set -euo pipefail

# A new checkout may be on a system where only python3 exists.
PY="${PYTHON_BIN:-$(command -v python3 || command -v python || true)}"
[ -n "$PY" ] || { echo "No python3 on PATH. Set PYTHON_BIN=/path/to/python" >&2; exit 1; }
cd "$(dirname "$0")/.."

GPU_A="${GPU_A:-cuda:0}"          # main classification and regression
GPU_B="${GPU_B:-cuda:1}"          # extensions, comparisons, ablations
GPU_C="${GPU_C:-cuda:2}"          # prototype sharing
# The paper's run: five seeds, 100 epochs. Either can be shortened from the
# environment, for a smoke test that walks all eight stages in hours instead of
# days. It trains fewer and shorter runs, so what it produces is not the paper's
# result; the figure steps that would otherwise pass it off as the paper's are
# skipped with a line each (step_plot_paper below).
#   SEEDS=0 EPOCHS=3 bash runs/rerun_everything.sh
# SCFF, CwComp and distance-forward use
# their own fixed training budgets even in a short run.
SEEDS="${SEEDS:-0 1 2 3 4}"
EPOCHS="${EPOCHS:-100}"
case "$EPOCHS" in ''|*[!0-9]*|0) echo "EPOCHS must be a positive integer, got '$EPOCHS'" >&2; exit 1;; esac
WORKERS=4
STATUS=""
[ "${1:-}" = "--status" ] && STATUS="--status"

say() { printf '\n========== %s\n' "$1"; }

# Every command below is tagged with the figure or table it feeds, so a log
# can be read back without the script beside it.
#
#   step      the runner has its own --status and is given it
#   step_live the runner has no --status, or the stage has nothing to
#             dry-run, so a dry run prints the command instead of running it
step() {
    local label="$1"; shift
    printf '\n-- %s\n' "$label"
    "$@"
}
step_plot() {
    local label="$1" figure="$2"; shift 2
    printf '\n-- %s\n' "$label"
    if [ -n "$STATUS" ]; then
        echo "   would run: $PY -u core/plotting.py $figure $*"
    else
        "$PY" -u core/plotting.py "$figure" "$@"
    fi
}
# Is this the paper's run? Decided once, so the figure steps can say so.
PAPER_RUN=yes
{ [ "$SEEDS" = "0 1 2 3 4" ] && [ "$EPOCHS" = 100 ]; } || PAPER_RUN=no
SHORT_RUN="SEEDS=\"$SEEDS\" EPOCHS=$EPOCHS"

# Figures of the paper's run, and only of the paper's run. Some index seeds 0-4
# directly, or read a results folder with the epoch count in its name, and fail;
# the rest would succeed and draw something that looks like the published
# figure from records that are not. Under a shorter run each is skipped with a
# line, so the steps after it still run. Steps left on plain step_plot name the
# seeds and epochs in the files they write, so they cannot be mistaken.
step_plot_paper() {
    if [ "$PAPER_RUN" = no ]; then
        printf '\n-- %s\n   skipped: this draws the paper'"'"'s figure; %s\n' "$1" "$SHORT_RUN"
        return 0
    fi
    step_plot "$@"
}
step_live_paper() {
    local label="$1"; shift
    if [ "$PAPER_RUN" = no ]; then
        printf '\n-- %s\n   skipped: this draws the paper'"'"'s figure; %s\n' "$label" "$SHORT_RUN"
        return 0
    fi
    step_live "$label" "$@"
}


step_live() {
    local label="$1"; shift
    printf '\n-- %s\n' "$label"
    if [ -n "$STATUS" ]; then
        echo "   would run: $*"
    else
        "$@"
    fi
}

# ------------------------------------------------------------ stage 0, data
# Neither results/ nor datasets/ is part of the repository: a fresh checkout
# carries no data and no output. Every runner creates its own output folder,
# but the comparison runners default --download to off and name their output
# after a hash of their own source, so fetching the data here rather than
# changing that default leaves their completed runs addressable.
say "0/6  datasets"
if [ -n "$STATUS" ]; then
    "$PY" -u datasets/fetch_datasets.py --status
else
    step "MNIST and Fashion-MNIST into datasets/" \
        "$PY" -u datasets/fetch_datasets.py
fi

# ---------------------------------------------------------------- stage 1
# Main results: both classification rows and the regression row of Fig. 3.
# --seeds matters: the figure requires exactly five seeds per method, and the
# regression output folder is only named *_5seeds_* when all five are present.
# Nothing here needs results from an earlier run of anything else.
say "1/6  main classification and regression"
step "Fig. 3a + 3b   MLP and CNN classification" \
    "$PY" -u benchmarks/sweep_classification.py --seeds $SEEDS --device "$GPU_A" \
    --epochs $EPOCHS --train-size 60000 --num-workers $WORKERS $STATUS
step "Fig. 3c        synthetic MLP and MNIST CNN regression" \
    "$PY" -u regression/sweep_regression.py --seeds $SEEDS --device "$GPU_A" \
    --epochs $EPOCHS --tasks function1 function2 mnist-cnn --mnist-train-size 60000 \
    --num-workers $WORKERS --cache-data $STATUS

# ---------------------------------------------------------------- stage 2
# ResNet and Transformer. The grouped-DD sweep reads the plain sweep's runs,
# so it has to come second.
say "2/6  ResNet and Transformer extensions"
step "Fig. 3d        ResNet5 and Transformer, FF and BP" \
    "$PY" -u extensions/sweep_resnet_transformer.py --seeds $SEEDS --device "$GPU_B" \
    --solvers ff_ad ff_dd bp_ad bp_dd --epochs $EPOCHS --directions 10 --num-workers $WORKERS --download $STATUS
# ---------------------------------------------------------------- stage 3
say "3/6  comparison with other methods"
step "Fig. 4         Fashion-MNIST CNN BP baselines at 12 channels" \
    "$PY" -u cnn/sweep_cnn_fmnist_bp_c12.py --seeds $SEEDS --epochs $EPOCHS --device "$GPU_B" \
    --num-workers $WORKERS $STATUS
step "Fig. 4         Hinton's supervised Forward-Forward (AD)" \
    "$PY" -u comparison/benchmark_hinton_ff.py --models mlp --seeds $SEEDS --device "$GPU_B" \
    --epochs $EPOCHS --num-workers $WORKERS --download $STATUS
step "Fig. 4         Hinton's Forward-Forward (DD, one direction)" \
    "$PY" -u comparison/benchmark_hinton_ff_dd.py --models mlp --seeds $SEEDS --device "$GPU_B" \
    --epochs $EPOCHS --num-workers $WORKERS --download $STATUS
step "Fig. 4         SCFF, plus full DD training" \
    "$PY" -u comparison/benchmark_scff.py --models mlp --seeds $SEEDS --device "$GPU_B" \
    --num-workers $WORKERS --download $STATUS
step "Fig. 4         CwComp" \
    "$PY" -u comparison/benchmark_cwcomp.py --seeds $SEEDS --device "$GPU_B" --download $STATUS
step "Fig. 4         DF-O" \
    "$PY" -u comparison/benchmark_distance_forward.py --seeds $SEEDS --device "$GPU_B" --download $STATUS
# ---------------------------------------------------------------- stage 4
# Supplementary ablations.
say "4/6  Supplementary ablations"
step_live "SI             MLP prototype dimension, linear-default (published arm)" \
    "$PY" -u mlp/sweep_mlp_prototype_dimension.py --projection linear-default \
    --seeds $SEEDS --epochs $EPOCHS --device "$GPU_B" --num-workers $WORKERS
step_live "SI             CNN prototype dimension, linear projection" \
    "$PY" -u cnn/sweep_cnn_prototype_dimension.py --projections linear \
    --seeds $SEEDS --epochs $EPOCHS --device "$GPU_B" --num-workers $WORKERS
step_live "SI             shared and independent prototype accuracy" \
    "$PY" -u core/plotting.py shared-simplex --accuracy-only --seeds $SEEDS \
    --epochs "$EPOCHS" --device "$GPU_C" --num-workers "$WORKERS"
# DD direction count. Both datasets: the combined figure reads
# mnist_dd_directions and fmnist_dd_directions.
step "SI direction sweep (a)   MNIST, P = 1..10" \
    "$PY" -u mlp/sweep_mlp_dd_direction_count.py --dataset MNIST --seeds $SEEDS \
    --epochs $EPOCHS --directions 1 2 3 4 5 6 7 8 9 10 --device "$GPU_B" \
    --num-workers $WORKERS $STATUS
step "SI direction sweep (b)   Fashion-MNIST, P = 1..10" \
    "$PY" -u mlp/sweep_mlp_dd_direction_count.py --dataset FashionMNIST --seeds $SEEDS \
    --epochs $EPOCHS --directions 1 2 3 4 5 6 7 8 9 10 --device "$GPU_B" \
    --num-workers $WORKERS $STATUS
# Layerwise accuracy at P=1.
step "Fig. 4 + SI    per-layer accuracy, FF+AD against FF+DD" \
    "$PY" -u benchmarks/sweep_layerwise_accuracy.py --seeds $SEEDS --epochs $EPOCHS \
    --device "$GPU_B" --num-workers $WORKERS $STATUS
step "Fig. 4         spatial-label FF-CNN (Scodellaro et al.)" \
    "$PY" -u cnn/sweep_cnn_spatial_label_ff.py --seeds $SEEDS --epochs $EPOCHS \
    --device "$GPU_B" $STATUS

# Feature caches. These only do inference, but they read the checkpoints the
# stages above wrote, so they must come after them.
say "5/6  feature caches"
step_plot_paper "SI features    MLP and CNN FF+DD features at P = 1" si-dd-features
step_plot "SI features    ResNet and Transformer, si_extension_features/*.npz" si-extension-features

# ---------------------------------------------------------------- stage 6
# Figures.
say "6/6  figures"
step_live_paper "Fig. 4         compare trained methods" \
    "$PY" -u comparison/plot_comparison.py --seeds $SEEDS
step_plot_paper "SI             layerwise features in the circular projection" si-circular-features
step_plot_paper "SI             the two direction sweeps, one figure" dd-directions
step_plot_paper "SI             ResNet5 extension comparison" si-resnet
step_plot_paper "SI             Transformer extension comparison" si-transformer

say "Done with the digital results."
