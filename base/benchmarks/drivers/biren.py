# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Native torch.supa adapter bound to the current container's verified Biren UUID."""
import hashlib
import json
import os
from pathlib import Path

import torch
import torch_br  # noqa: F401  (registers the SUPA PrivateUse1 backend)

from base.vendors.biren.provider import binding_records, validate_uuid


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
        raise RuntimeError('Biren runtime binding belongs to a different context/run')
    if not torch.supa.is_available():
        raise RuntimeError('SUPA runtime unavailable')
    observed = []
    import pybrml
    pybrml.brmlInit()
    count = pybrml.brmlDeviceGetCount()
    count = count.value if hasattr(count, 'value') else count
    if count != len(context['host']['devices']):
        raise RuntimeError('Biren runtime environment drift: brml count differs from the host selection')
    for index in range(count):
        handle = pybrml.brmlDeviceGetHandleByIndex(index)
        observed.append(validate_uuid(pybrml.brmlDeviceGetUUID(handle)))
    expected = binding_records(context['host']['devices'], observed)
    if len(expected) != len(context['host']['devices']) or record.get('observed_uuids') != observed or record.get('bindings') != expected:
        raise RuntimeError('Biren worker UUID set differs from the container binding')
    identity = (context['run_id'], context_hash, tuple(item['serial_or_uuid'] for item in expected))
    if _identity is not None and identity != _identity:
        raise RuntimeError('Biren driver cannot switch context after initialization')
    if _binding is None:
        _select_device(expected[0]['framework_logical_id'])
    _bindings, _binding, _identity = expected, expected[0], identity
    return _binding


def _select_device(logical_id):
    setter = getattr(torch.supa, 'set_device', None)
    if setter is not None:
        setter(logical_id)


def binding(local_rank=0):
    """Return the verified binding record for one rank."""
    if _binding is None:
        initialize()
    matches = [item for item in (_bindings or []) if item['framework_local_rank'] == local_rank]
    if len(matches) != 1:
        raise RuntimeError('rank differs from the verified Biren binding')
    return matches[0]


def device(local_rank=0):
    return torch.device(binding(local_rank)['framework_device_name'])


def set_device(local_rank=0):
    """Make this rank's verified device the current one."""
    global _active_rank
    _select_device(binding(local_rank)['framework_logical_id'])
    _active_rank = local_rank


def synchronize():
    torch.supa.synchronize(device(_active_rank))


def seed(value):
    torch.supa.manual_seed_all(value)


def memory_info():
    return torch.supa.mem_get_info(device(_active_rank))


def is_out_of_memory(error):
    return isinstance(error, torch.OutOfMemoryError)


def set_float32():
    torch.backends.supa.matmul.allow_tf32 = False


def evidence():
    initialize()
    return {'binding': _binding, 'bindings': _bindings, 'run_id': _identity[0], 'context_sha256': _identity[1],
            'worker_pid': os.getpid(), 'worker_parent_pid': os.getppid(),
            'pid_namespace': os.readlink('/proc/self/ns/pid'),
            'supa_matmul_allow_tf32': torch.backends.supa.matmul.allow_tf32,
            'precision_scope': 'native inputs/outputs as recorded by the case; the BR166 GEMM path does not '
                               'certify internal arithmetic and its accuracy is separately recorded',
            'fallback_scope': 'UUID binding, tensor placement and locked native route; no universal fallback exclusion'}
