# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Cambricon BR166 worker device binding over the torch-br PrivateUse1 backend.

torch_mlu renames the PrivateUse1 namespace to ``mlu`` at import time; device
strings are only parseable after that import (the runner imports this module
before touching the device through flagprof.vendors.execution wiring).
"""
TORCH_DEVICE = 'mlu'
MODEL_MARKERS = ('Cambricon166M',)
SMI = 'cnmon'
BACKENDS = ('gloo',)


def initialize(rank):
    import torch_mlu  # registers and renames the PrivateUse1 namespace to mlu
    import torch
    device = 'mlu:' + str(rank)
    torch.mlu.set_device(device)
    return device


def physical_identity(device):
    from .telemetry import STACK
    return STACK.physical_identity(device)
