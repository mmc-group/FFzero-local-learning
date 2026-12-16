"""Image and synthetic datasets for the shared MLP and CNN training loop."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import datasets, transforms

DATA_ROOT = Path(__file__).resolve().parents[1] / 'datasets'


def _normalize_image(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


class FloatLabelDataset(Dataset):
    """Map MNIST digits to scalar targets in [-1, 1]."""

    def __init__(self, base_dataset):
        self.base_dataset = base_dataset

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        x, y = self.base_dataset[idx]
        return x, 2 * (torch.tensor(float(y), dtype=torch.float32) / 9 - 0.5)


def _image_datasets(opt):
    regression = opt['task'] == 'regression'
    steps = [transforms.ToTensor(), _normalize_image]
    if opt.get('downsample'):
        steps.append(torch.nn.AdaptiveAvgPool2d(opt['input_dim']))
    if opt['model'] == 'mlp':
        steps.append(torch.flatten)
    transform = transforms.Compose(steps)
    dataset = {'MNIST': datasets.MNIST, 'FashionMNIST': datasets.FashionMNIST}[opt['dataset']]

    def load(train):
        data = dataset(root=DATA_ROOT, train=train, download=True, transform=transform)
        if not regression and opt['dataset'] == 'MNIST' and opt['num_classes'] < 10:
            indices = [i for i, y in enumerate(data.targets.tolist()) if y in opt['classes']]
            return Subset(data, indices)
        return data

    train, test = load(True), load(False)
    if opt.get('train_size') is not None:
        count = int(opt['train_size'])
        if not 0 < count <= len(train):
            raise ValueError(f"train_size must be in [1, {len(train)}], got {count}")
        if count < len(train):
            # Keep subset selection independent of model initialization.
            generator = torch.Generator().manual_seed(int(opt.get('seed', 0)))
            indices = torch.randperm(len(train), generator=generator)[:count].tolist()
            train = Subset(train, indices)
    if regression:
        return FloatLabelDataset(train), FloatLabelDataset(test)
    return train, test


def _synthetic_datasets(opt):
    """Add noise to training targets and scale both splits by the noisy training range."""
    n_total, n_train = 12000, 10000
    if opt['dataset'] == 'function1':
        x = np.random.uniform(-1, 1, (n_total, 2))
        y = np.sin(x[:, 0]) + np.cos(x[:, 1])
    else:
        x = np.random.uniform(-1, 1, (n_total, 5))
        y = (np.exp(x[:, 0]) * np.sin(x[:, 1])
             + x[:, 2] * np.cos(x[:, 3]) - x[:, 4] * x[:, 0])

    perm = np.random.permutation(n_total)
    train, test = perm[:n_train], perm[n_train:]
    y_train = y[train]
    y_train = y_train + 0.05 * np.std(y_train) * np.random.randn(n_train)
    low, high = y_train.min(), y_train.max()

    def split(indices, targets):
        scaled = 2 * (targets - low) / (high - low) - 1
        return TensorDataset(
            torch.tensor(x[indices], dtype=torch.float32).to(opt['device']),
            torch.tensor(scaled, dtype=torch.float32).to(opt['device']),
        )

    return split(train, y_train), split(test, y[test])


def data_loader(opt):
    if opt['task'] == 'regression' and opt['dataset'] in ('function1', 'function2'):
        train, test = _synthetic_datasets(opt)
    else:
        train, test = _image_datasets(opt)

    kwargs = opt['kwargs'] if opt['task'] == 'classification' else {}
    train_loader = DataLoader(train, batch_size=opt['batch_size'], shuffle=True, **kwargs)
    test_loader = DataLoader(test, batch_size=opt['batch_size'], shuffle=False, **kwargs)

    if opt.get('cache_regression_data', False):
        if opt['task'] != 'regression' or opt['dataset'] != 'MNIST':
            raise ValueError('Regression data caching is only supported for MNIST')
        # These MNIST transforms are deterministic. Materialize the exact same
        # samples once without iterating a DataLoader or consuming shuffle RNG.
        def cached(loader, shuffle):
            samples = [loader.dataset[i] for i in range(len(loader.dataset))]
            x, y = zip(*samples)
            return DataLoader(TensorDataset(torch.stack(x), torch.stack(y)),
                              batch_size=loader.batch_size, shuffle=shuffle)
        train_loader = cached(train_loader, True)
        test_loader = cached(test_loader, False)

    return train_loader, test_loader, opt
