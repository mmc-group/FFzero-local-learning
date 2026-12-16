"""Train MLP and CNN models for classification and regression."""

import logging

import numpy as np
import torch
from core.core import ref_vectors, compute_max_angle_degrees
from core.data_loader import data_loader
from core.solver import solver


def _configure_model(opt, train_loader):
    """Set input and output sizes while preserving reference sampling order."""
    regression = opt['task'] == 'regression'
    if regression:
        opt['num_classes'] = 1
    if opt['model'] == 'cnn':
        if not regression:
            opt['num_classes'] = 10
        # References use output channels only.
        opt['ref'] = ref_vectors(opt)
        opt['cnn_channels'] = [train_loader.dataset[0][0].shape[0]] + opt['cnn_channels']
        return

    # FF predicts a scalar by cosine similarity, BP uses a scalar output.
    output_dim = 10 if 'ff' in opt['solver'] else 1
    synthetic_dims = {'function1': 2, 'function2': 5}
    if opt['dataset'] in synthetic_dims:
        input_dim = synthetic_dims[opt['dataset']]
        opt['mlp_ref_dim'] = opt['mlp_ref_dim'][:-1] + [output_dim]
    else:
        side = opt['input_dim'] if opt['downsample'] else 28
        input_dim = side ** 2

    opt['ref'] = ref_vectors(opt)
    opt['mlp_layer_dim'] = [input_dim] + opt['mlp_ref_dim']
    if regression:
        opt['mlp_layer_dim'][-1] = output_dim


def main(opt):

    np.random.seed(opt['seed'])
    torch.manual_seed(opt['seed'])
    train_loader, test_loader, opt = data_loader(opt)

    logger = logging.getLogger('paper_console')
    logger.handlers.clear()
    logger.addHandler(logging.StreamHandler())
    logger.setLevel(logging.INFO)
    logger.propagate = False

    class FinalVote(logging.Handler):
        value = None

        def emit(self, record):
            message = record.getMessage()
            if message.startswith('majority voting -- train acc:'):
                self.value = float(message.rsplit('test acc:', 1)[1])

    final_vote = FinalVote()
    logger.addHandler(final_vote)
    logger.info('starting\n')

    _configure_model(opt, train_loader)
    angle_deg = compute_max_angle_degrees(opt['num_classes'])
    
    logger.info("Maximal angle for {} classes: {} degrees".format(opt['num_classes'], round(angle_deg)))
    opt['logger'] = logger
    train_acc_all = []
    test_acc_all = []
    final_votes = []

    # Run training multiple times
    for run_idx in range(opt['num_runs']):

        print(f"\n=== Starting run {run_idx+1}/{opt['num_runs']} ===")
        final_vote.value = None
        _, _, _, train_acc_hist, test_acc_hist = solver(train_loader, test_loader, opt)

        train_acc_all.append(train_acc_hist)
        test_acc_all.append(test_acc_hist)
        final_votes.append(final_vote.value)

    logger.removeHandler(final_vote)

    return {
        'final_vote_accuracy_all': final_votes,
        'train_accuracy_all': train_acc_all,
        'test_accuracy_all': test_acc_all,
    }

