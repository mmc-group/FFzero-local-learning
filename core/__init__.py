"""Shared implementation modules.

This file exists so that `import core.run_paths` resolves to this directory.
The scripts put both the repository root and this folder on sys.path, so
without it `import core` found core/core.py instead and every dotted import
failed with "'core' is not a package".
"""
