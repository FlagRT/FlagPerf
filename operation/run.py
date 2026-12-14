#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Vendor-neutral operation CLI. Help and dry-run do not import device libraries."""
import pathlib


def _py38_path_shim():
    """Python 3.8 hosts (HWJ) lack pathlib.Path.is_relative_to; install the
    equivalent containment semantics once before runtime modules use it."""
    if hasattr(pathlib.Path, 'is_relative_to'):
        return
    def _is_relative_to(self, *other):
        try:
            self.relative_to(*other)
            return True
        except ValueError:
            return False
    pathlib.Path.is_relative_to = _is_relative_to


_py38_path_shim()

from runtime.cli import main

if __name__ == '__main__':
    raise SystemExit(main())
