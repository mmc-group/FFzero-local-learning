"""Paired simplex references for the supplementary MLP comparison."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BENCHMARKS = ROOT / 'benchmarks'
MODES = ('independent', 'shared_hidden')


def code_hash():
    h = hashlib.sha256()
    for path in [Path(__file__), BENCHMARKS / 'training_harness.py',
                 BENCHMARKS / 'train_one_classification.py',
                 ROOT / 'core/core.py', ROOT / 'core/solver.py',
                 ROOT / 'core/data_loader.py']:
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def reference_factory(original, mode):
    def make_refs(opt):
        # Generate every original reference first, preserving the paired RNG state
        # and the independently sampled 10-dimensional output reference.
        refs = original(opt)
        if mode == 'shared_hidden':
            for layer in range(1, 5):
                refs[f'layer_{layer}'] = refs['layer_0'].clone()
        return refs
    return make_refs
