# FFzero-local-learning

This repository contains the implementation code for paper: Guo et al., [Local learning for stable backpropagation-free neural network training towards physical learning](https://arxiv.org/abs/2603.24790), _Arxiv:2603.24790._

## Installation

To install dependencies, run

```bash
git clone https://github.com/mmc-group/FFzero-local-learning.git
cd FFzero-local-learning
micromamba env create -f environment.yml
micromamba activate ffzero
python datasets/fetch_datasets.py
```

## Repository structure

| Path | Contents |
|---|---|
| [core/](core/) | Models, training algorithms, data loaders and plotting utilities |
| [datasets/](datasets/) | Dataset download script and local data |
| [benchmarks/](benchmarks/) | MLP and CNN classification experiments |
| [mlp/](mlp/), [cnn/](cnn/) | Architecture-specific experiments and ablation studies |
| [regression/](regression/) | Synthetic functions and MNIST regression |
| [extensions/](extensions/) | ResNet5 and Transformer experiments |
| [onn/](onn/), [configs/](configs/) | Optical network simulation and hardware settings |
| [comparison/](comparison/) | Implementations of comparison methods |
| [runs/](runs/) | Experiment launcher and scripts for running multiple experiments |

## Run a single experiment

Run each command from the repository root with the `ffzero` environment active. Choose one training method per run. `bp` trains the network end to end and `ff` trains locally. `ad` uses automatic differentiation and `dd` uses directional derivatives. FFzero corresponds to `ff_dd`.

### MLP

Classify MNIST digits with five hidden layers of 50 units each.

```bash
bash runs/run.sh mlp --method bp_ad
bash runs/run.sh mlp --method bp_dd
bash runs/run.sh mlp --method ff_ad
bash runs/run.sh mlp --method ff_dd
```

### CNN

Classify Fashion-MNIST images with two convolutional layers of 16 channels each.

```bash
bash runs/run.sh cnn --method bp_ad
bash runs/run.sh cnn --method bp_dd
bash runs/run.sh cnn --method ff_ad
bash runs/run.sh cnn --method ff_dd
```

### Regression

Fit the first synthetic function with two hidden layers of 50 units each.

```bash
bash runs/run.sh regression --method bp_ad
bash runs/run.sh regression --method bp_dd
bash runs/run.sh regression --method ff_ad
bash runs/run.sh regression --method ff_dd
```

### ResNet5

Train ResNet5 on Fashion-MNIST.

```bash
bash runs/run.sh resnet --method bp_ad
bash runs/run.sh resnet --method bp_dd
bash runs/run.sh resnet --method ff_ad
bash runs/run.sh resnet --method ff_dd
```

### Transformer

Train a two-block Transformer on Fashion-MNIST. FFzero uses grouped directional derivatives and freezes LayerNorm parameters.

```bash
bash runs/run.sh transformer --method bp_ad
bash runs/run.sh transformer --method bp_dd
bash runs/run.sh transformer --method ff_ad
bash runs/run.sh transformer --method ff_dd
```

### Optical neural network (ONN)

Train three simulated photonic meshes on MNIST images downsampled to 14 × 14 pixels.

```bash
bash runs/run.sh onn --method bp_ad
bash runs/run.sh onn --method bp_dd
bash runs/run.sh onn --method ff_ad
bash runs/run.sh onn --method ff_dd
```

### Comparison methods

Choose a baseline with `--baseline` and train it on MNIST with automatic differentiation (`ad`) or directional derivatives (`dd`). Omit `--method` to run both.

```bash
# Hinton’s Forward-Forward (MLP)
bash runs/run.sh comparison --baseline hinton --method ad
bash runs/run.sh comparison --baseline hinton --method dd

# SCFF (MLP)
bash runs/run.sh comparison --baseline scff --method ad
bash runs/run.sh comparison --baseline scff --method dd

# CwComp (CNN)
bash runs/run.sh comparison --baseline cwcomp --method ad
bash runs/run.sh comparison --baseline cwcomp --method dd

# Distance-Forward (MLP by default, also supports --models cnn)
bash runs/run.sh comparison --baseline distance_forward --method ad
bash runs/run.sh comparison --baseline distance_forward --method dd

# FF-CNN (CNN)
bash runs/run.sh comparison --baseline ffcnn --method ad
bash runs/run.sh comparison --baseline ffcnn --method dd
```

## Run all experiments

Run the digital benchmarks, comparison methods and supplementary studies, followed by the four optical training methods.

```bash
bash runs/run.sh all
```

Results are saved under `results/`. For individual plots, see [runs/reproduce_plots.sh](runs/reproduce_plots.sh).
