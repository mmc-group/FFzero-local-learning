"""Reference vectors for MLP and CNN classification and regression."""

import numpy as np
import torch


def compute_max_angle_degrees(num_classes):
    """Return the angle between two distinct regular simplex vertices."""
    if num_classes == 1:
        return 0.0
    return np.degrees(np.arccos(-1 / (num_classes - 1)))


def haar_measure_real(n):
    """Sample a Haar rotation in SO(n) using Mezzadri's QR construction."""
    while True:
        q, r = np.linalg.qr(np.random.randn(n, n))
        q = q * np.sign(np.diag(r))
        if np.linalg.det(q) > 0:
            return q


def simplex_vectors(dimension, classes):
    """Center, normalize and randomly rotate one basis vector per class."""
    if classes > dimension:
        raise ValueError("Reference dimension must be at least the class count.")
    basis = np.zeros((classes, dimension))
    basis[:, :classes] = np.eye(classes)
    simplex = basis - basis.mean(axis=0)
    for row in simplex:
        norm = np.linalg.norm(row)
        if norm > 0:
            row /= norm
    return simplex @ haar_measure_real(dimension)


def ref_vectors(opt):
    """Sample one reference set per dense layer or per convolutional channel."""
    def sample(dim):
        if opt['task'] == 'regression':
            ref = np.random.randn(opt['num_classes'], dim)
            ref = ref / np.linalg.norm(ref, axis=1, keepdims=True)
        else:
            ref = simplex_vectors(dim, opt['num_classes'])
        return torch.tensor(ref).to(opt['device'])

    if opt['model'] == 'mlp':
        dimensions = opt['mlp_ref_dim']
        conv_count = 0
    elif opt['model'] == 'cnn':
        dimensions = opt['cnn_ref_dim'] + opt['cnn_fc_ref_dim']
        conv_count = len(opt['cnn_ref_dim'])
    else:
        raise ValueError(f"Unsupported reference model: {opt['model']}")

    refs = {}
    for i, dim in enumerate(dimensions):
        if i < conv_count:
            refs[f'layer_{i}'] = [sample(dim) for _ in range(opt['cnn_channels'][i])]
        else:
            refs[f'layer_{i}'] = sample(dim)
    return refs
