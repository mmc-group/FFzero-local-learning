"""Full-image MNIST downsampling and amplitude encoding (no centre cropping)."""
import numpy as np


def downsample_mnist(images, size=14):
    """2x2 area-average 28x28 pixels to 14x14; peak-normalize each image.

    Accepts flattened (N, 784) or image-shaped (N, 28, 28) real/complex
    amplitudes. Returns complex64 (N, 196), preserving zero input phase.
    """
    if size not in (7, 14, 28):
        raise ValueError("Image size must be 7, 14 or 28")
    factor = 28 // size
    images = np.asarray(images)
    if images.ndim == 2 and images.shape[1] == 784:
        images = images.reshape(-1, 28, 28)
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError('Expected (N, 784) or (N, 28, 28) MNIST images')
    reduced = images.reshape(-1, size, factor, size, factor).mean(axis=(2, 4))
    reduced = reduced.reshape(-1, size * size)
    peak = np.maximum(np.abs(reduced).max(axis=1, keepdims=True), 1e-8)
    return (reduced / peak).astype(np.complex64)


def downsample_mnist_14(images):
    """Compatibility wrapper for the existing 14x14 runner."""
    return downsample_mnist(images, 14)
