# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
# Licensed under the Apache License, Version 2.0.
"""Backward-compatible shim for ``flagprof.training.ObservationSession``.

Prefer importing directly from the installed ``flagperf-inference`` package::

    from flagprof.training import ObservationSession
"""
from flagprof.training import ObservationSession

__all__ = ["ObservationSession"]
