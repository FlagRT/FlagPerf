# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""PPU worker device binding; no tracing gate variable exists on the locked stack."""
TORCH_DEVICE = 'cuda'
MODEL_MARKERS = ('PPU',)
SMI = 'ppu-smi'
BACKENDS = ('nccl', 'flagcx')
TRAINING_BACKENDS = {'nccl': 'nccl', 'gloo': 'gloo'}


def initialize(rank):
    import torch
    device='cuda:'+str(rank)
    torch.cuda.set_device(device)
    return device


def physical_identity(device):
    from .telemetry import STACK
    return STACK.physical_identity(device)
