#!/usr/bin/env bash
# Run with the ffzero environment active. This script uses no external figure assets.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --features-only ) ]]; then
    echo "Usage: bash runs/reproduce_plots.sh [--features-only]" >&2
    exit 2
fi
if [[ $# -eq 0 ]]; then
    python datasets/fetch_datasets.py

    # Main 3a and 3b. Save one plot per model and dataset.
    bash runs/run.sh classification --model mlp --datasets MNIST
    bash runs/run.sh classification --model mlp --datasets FashionMNIST
    bash runs/run.sh classification --model cnn --datasets MNIST
    bash runs/run.sh classification --model cnn --datasets FashionMNIST

    # Main 3c. Preserve raw R² in the CSV and clip only the plotted values.
    reg=results/experiments/paper_regression
    python regression/sweep_regression.py --output-dir "$reg"
    for task in function1 function2 mnist-cnn; do
        python core/plotting.py regression "$reg/runs.csv" --tasks "$task" --plot-style boxplot --clip-negative-r2 --output "$reg/$task.png"
    done

    # Main 3d. The extension runner includes grouped FF+DD.
    bash runs/run.sh extensions
    python core/plotting.py si-resnet
    python core/plotting.py si-transformer

    # Main 4. Generate the missing 12-channel baselines and train each comparison method.
    python cnn/sweep_cnn_fmnist_bp_c12.py --device cuda:0
    python benchmarks/sweep_layerwise_accuracy.py --device cuda:0
    python comparison/benchmark_hinton_ff.py --models mlp --device cuda:0
    python comparison/benchmark_hinton_ff_dd.py --models mlp --device cuda:0
    python comparison/benchmark_scff.py --models mlp --device cuda:0
    python comparison/benchmark_cwcomp.py --device cuda:0
    python comparison/benchmark_distance_forward.py --device cuda:0
    python cnn/sweep_cnn_spatial_label_ff.py --device cuda:0

    # Main 4a–d. Each invocation writes its own accuracy CSV, PDF and PNG.
    python comparison/plot_comparison.py --models mlp --datasets MNIST
    python comparison/plot_comparison.py --models mlp --datasets FashionMNIST
    python comparison/plot_comparison.py --models cnn --datasets MNIST
    python comparison/plot_comparison.py --models cnn --datasets FashionMNIST

    # Main 5b and 5c. Draw the four-method accuracy plot and each trained mesh separately.
    bash runs/run.sh onn --method all
    python core/plotting.py onn-accuracy-bar
    # Supplementary 1a and 1b.
    python mlp/sweep_mlp_dd_direction_count.py --dataset MNIST --device cuda:0
    python mlp/sweep_mlp_dd_direction_count.py --dataset FashionMNIST --device cuda:0

    # Supplementary 2 and 3. The data loader reads ../datasets from the working directory.
    python mlp/sweep_mlp_prototype_dimension.py --projection linear-default --device cuda:0
    python cnn/sweep_cnn_prototype_dimension.py --projections linear --device cuda:0

    # Supplementary 4. Train and capture shared and independent prototypes.
    python core/plotting.py shared-simplex --accuracy-only --device cuda:0

    # Supplementary 5, 6, 9b and 10b. Read the checkpoints from main 3d and 4.
    python core/plotting.py si-dd-features --models mlp
    python core/plotting.py si-dd-features --models cnn
    python core/plotting.py si-extension-features
fi

# Export each circular projection separately with a common scale per model.
python - <<'PY'
from core import plotting as p
import numpy as np

def export_panels(kind, items):
    figures = []
    limit = 1.0
    for name, features, refs, labels in items:
        fig, ax = p.plt.subplots(figsize=(7, 7))
        extent = p.draw_panel(ax, name, features.astype(float), refs.astype(float), labels)
        if not np.isfinite(extent):
            raise ValueError(f"Nonfinite projection for {kind} {name}")
        limit = max(limit, extent)
        figures.append((fig, ax))
    for index, (fig, ax) in enumerate(figures, 1):
        p.format_panels([ax], [(0, 0)], limit)
        fig.tight_layout()
        p.save(fig, p.FIGURES_OUT / "individual" / kind / f"panel_{index}")

with np.load(p.PAPER_ONN / 'ff_dd/features_before_after.npz') as data:
    export_panels("onn", ((f'MZI mesh {i+1}', data[f'after_{i}'], data[f'refs_{i}'], data['labels'])
                          for i in range(3)))
for kind in ("mlp", "cnn", "resnet", "transformer"):
    export_panels(kind, p.panels(kind))
print(p.FIGURES_OUT / "individual")
PY
