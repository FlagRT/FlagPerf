# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Cambricon MLU590 worker device binding over the torch_mlu PrivateUse1 backend.

torch_mlu renames the PrivateUse1 namespace to ``mlu`` at import time; device
strings are only parseable after that import (the runner imports this module
before touching the device through flagprof.vendors.execution wiring).
"""
TORCH_DEVICE = 'mlu'
TORCH_EXTENSION = 'torch_mlu'
VISIBLE_DEVICES_ENV = 'MLU_VISIBLE_DEVICES'
MODEL_MARKERS = ('MLU590-M9',)
SMI = 'cnmon'
BACKENDS = ('gloo',)
# torch_mlu's ProcessGroupCNCL handles mlu tensors; CPU control traffic
# (DDP shape verification broadcasts) stays on gloo. Pure 'cncl' fails
# those broadcasts ("No backend type associated with device type cpu",
# 2026-12-14 probe), so the hybrid backend is the registered contract.
TRAINING_BACKENDS = {'cncl': 'cpu:gloo,mlu:cncl'}


def initialize(rank):
    import torch_mlu  # registers and renames the PrivateUse1 namespace to mlu
    import torch
    device = 'mlu:' + str(rank)
    torch.mlu.set_device(device)
    return device


def physical_identity(device):
    from .telemetry import STACK
    return STACK.physical_identity(device)
