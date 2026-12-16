"""FF classification readout (equation 11)."""
import torch
from torch.nn.functional import one_hot


def majority_vote(predictions, num_classes=10):
    """Count all layers, using the last prediction whenever the mode is tied."""
    counts = one_hot(predictions.long(), num_classes).sum(dim=0)
    maximum, winner = counts.max(dim=1)
    tied = (counts == maximum[:, None]).sum(dim=1) > 1
    return torch.where(tied, predictions[-1].long(), winner)
