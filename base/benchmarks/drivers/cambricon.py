# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Native torch.mlu adapter bound to the current container's verified Cambricon UUID."""
import hashlib
import json
import os
from pathlib import Path

import torch
import torch_mlu  # noqa: F401  (registers the MLU PrivateUse1 backend)

from base.vendors.cambricon.provider import binding_records


_binding = None
_bindings = None
_identity = None
_active_rank = 0


def initialize():
    global _binding, _bindings, _identity
    context_path = Path(os.environ['FLAGPERF_HOST_CONTEXT'])
    raw = context_path.read_bytes()
    context = json.loads(raw)
    binding_path = Path(os.environ['FLAGPERF_RUNTIME_BINDINGS'])
    record = json.loads(binding_path.read_text())
    context_hash = hashlib.sha256(raw).hexdigest()
    if context.get('kind') != 'benchmark' or record.get('run_id') != context.get('run_id') or record.get('context_sha256') != context_hash:
        raise RuntimeError('Cambricon runtime binding belongs to a different context/run')
    if not torch.mlu.is_available():
        raise RuntimeError('MLU runtime unavailable')
    count = torch.mlu.device_count()
    if count != len(context['host']['devices']):
        raise RuntimeError('Cambricon runtime environment drift: device count differs from the host selection')
    from base.vendors.cambricon.provider import validate_uuid
    observed = [validate_uuid(torch.mlu.get_device_properties(index).uuid) for index in range(count)]
    expected = binding_records(context['host']['devices'], observed)
    if len(expected) != len(context['host']['devices']) or record.get('observed_uuids') != observed or record.get('bindings') != expected:
        raise RuntimeError('Cambricon worker UUID set differs from the container binding')
    identity = (context['run_id'], context_hash, tuple(item['serial_or_uuid'] for item in expected))
    if _identity is not None and identity != _identity:
        raise RuntimeError('Cambricon driver cannot switch context after initialization')
    if _binding is None:
        _select_device(expected[0]['framework_logical_id'])
    _bindings, _binding, _identity = expected, expected[0], identity
    return _binding


def _select_device(logical_id):
    setter = getattr(torch.mlu, 'set_device', None)
    if setter is not None:
        setter(logical_id)


def binding(local_rank=0):
    """Return the verified binding record for one rank."""
    if _binding is None:
        initialize()
    matches = [item for item in (_bindings or []) if item['framework_local_rank'] == local_rank]
    if len(matches) != 1:
        raise RuntimeError('rank differs from the verified Cambricon binding')
    return matches[0]


def device(local_rank=0):
    return torch.device(binding(local_rank)['framework_device_name'])


def set_device(local_rank=0):
    """Make this rank's verified device the current one."""
    global _active_rank
    _select_device(binding(local_rank)['framework_logical_id'])
    _active_rank = local_rank


def synchronize():
    torch.mlu.synchronize(device(_active_rank))


def seed(value):
    torch.mlu.manual_seed_all(value)


def memory_info():
    return torch.mlu.mem_get_info(device(_active_rank))


def is_out_of_memory(error):
    return isinstance(error, torch.OutOfMemoryError)


def set_float32():
    # Mirrors the pre-existing cambricon branch in drivers/utils.py: both the
    # mlu matmul flag and the cnnl flag exist on torch_mlu 1.32.2 (probe
    # 2026-12-14), so strict IEEE FP32 pins both.
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = False


def evidence():
    initialize()
    return {'binding': _binding, 'bindings': _bindings, 'run_id': _identity[0], 'context_sha256': _identity[1],
            'worker_pid': os.getpid(), 'worker_parent_pid': os.getppid(),
            'pid_namespace': os.readlink('/proc/self/ns/pid'),
            'mlu_matmul_allow_tf32': torch.backends.mlu.matmul.allow_tf32,
            'precision_scope': 'native inputs/outputs as recorded by the case; the MLU590 GEMM path does not '
                               'certify internal arithmetic and its accuracy is separately recorded',
            'fallback_scope': 'UUID binding, tensor placement and locked native route; no universal fallback exclusion'}
