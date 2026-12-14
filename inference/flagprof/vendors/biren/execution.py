# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Biren BR166 worker device binding over the torch-br PrivateUse1 backend.

torch_br renames the PrivateUse1 namespace to ``supa`` at import time; device
strings are only parseable after that import (the runner imports this module
before touching the device through flagprof.vendors.execution wiring).
"""
TORCH_DEVICE = 'supa'
TORCH_EXTENSION = 'torch_br'
VISIBLE_DEVICES_ENV = 'SUPA_VISIBLE_DEVICES'
MODEL_MARKERS = ('Biren166M',)
SMI = 'brsmi'
BACKENDS = ('gloo',)
TRAINING_BACKENDS = {'sccl': 'cpu:gloo,supa:sccl'}


def initialize(rank):
    import torch_br  # registers and renames the PrivateUse1 namespace to supa
    import torch
    device = 'supa:' + str(rank)
    torch.supa.set_device(device)
    return device


def physical_identity(device):
    from .telemetry import STACK
    return STACK.physical_identity(device)
