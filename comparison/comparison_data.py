"""Official train and test splits for CwComp and Distance-Forward."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_data(dataset, root, download):
    from torchvision.datasets import MNIST, FashionMNIST
    cls = MNIST if dataset == 'MNIST' else FashionMNIST
    arrays = []
    for training in (True, False):
        ds = cls(root=str(root), train=training, download=download)
        # Match core/data_loader.py: ToTensor then per-image min-max normalization.
        x = ds.data.float().unsqueeze(1) / 255
        low = x.amin((1, 2, 3), keepdim=True)
        high = x.amax((1, 2, 3), keepdim=True)
        x = (x-low)/(high-low+1e-8)
        arrays.extend([x, ds.targets.long()])
    if len(arrays[0]) != 60000 or len(arrays[2]) != 10000:
        raise ValueError('Official 60,000 training / 10,000 test split required')
    return arrays
