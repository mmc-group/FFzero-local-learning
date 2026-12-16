"""Locate a results folder or file whose name carries a code hash.

Every runner names its output after a hash of the code and settings that
produced it, so consumers cannot hold a fixed path: it changes whenever the
training code changes. These helpers find what is on disk instead, and when
nothing is there they say which script produces it rather than failing inside
``np.load`` or ``open``.
"""
from pathlib import Path


def _pick(matches, parent, pattern, producer):
    if not matches:
        raise FileNotFoundError(
            f"nothing matching {pattern!r} under {parent}. "
            f"Run {producer} first to produce it.")
    if len(matches) > 1:
        newest = max(matches, key=lambda p: p.stat().st_mtime)
        print(f"note: {len(matches)} runs match {pattern!r} under {parent.name}; "
              f"using the most recent, {newest.name}", flush=True)
        return newest
    return matches[0]


def run_dir(parent, producer, pattern='*', override=None):
    """Return the results directory under ``parent``, by pattern not by hash."""
    if override is not None:
        return Path(override)
    parent = Path(parent)
    return _pick(sorted(p for p in parent.glob(pattern) if p.is_dir()),
                 parent, pattern, producer)


def run_file(parent, producer, pattern, override=None):
    """Return the one file under ``parent`` matching ``pattern``."""
    if override is not None:
        return Path(override)
    parent = Path(parent)
    return _pick(sorted(p for p in parent.glob(pattern) if p.is_file()),
                 parent, pattern, producer)
