"""Simplex references and activations used by the paper's network extensions."""
import math

import torch
from torch.nn import functional as F


def apply_activation(values: torch.Tensor, name: str) -> torch.Tensor:
    if name == "relu":
        return F.relu(values)
    if name == "gelu":
        return F.gelu(values)
    raise ValueError(f"Unsupported activation: {name}.")


def make_simplex_etf(
    num_classes: int,
    feature_dim: int,
    seed: int,
) -> torch.Tensor:
    if feature_dim < num_classes - 1:
        raise ValueError(
            f"A {num_classes}-class simplex requires dimension >= "
            f"{num_classes - 1}, got {feature_dim}."
        )
    centering = (
        torch.eye(num_classes)
        - torch.ones(num_classes, num_classes) / num_classes
    )
    simplex = math.sqrt(num_classes / (num_classes - 1)) * centering
    _, _, right = torch.linalg.svd(simplex, full_matrices=False)
    minimal = simplex @ right[: num_classes - 1].T
    if feature_dim == num_classes - 1:
        return F.normalize(minimal, dim=1)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    frame, _ = torch.linalg.qr(
        torch.randn(feature_dim, num_classes - 1, generator=generator),
        mode="reduced",
    )
    return F.normalize(minimal @ frame.T, dim=1)
