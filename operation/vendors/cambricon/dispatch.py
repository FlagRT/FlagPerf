# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Observe torch-API calls in an isolated probe without replacing operators.

A TorchDispatchMode sits below autograd: on this stack it executes the vendor
kernels directly and the target's output loses its grad_fn, which breaks the
backward probe and once aborted fragile kernels. The capture therefore uses a
pass-through TorchFunctionMode (torch.overrides), which records the Python
torch-API calls with devices while leaving dispatch and autograd untouched.
Kernel-level correlation is available in principle: torch_mlu emits real
kineto kernel rows (cat='kernel', 2026-12-14 probe), unlike torch-br; this
capture still records placement rows only and claims no per-op kernel
attribution.
"""
from contextlib import contextmanager

from runtime.evidence import write


@contextmanager
def capture(root, adapter, observer, name):
    import torch
    from torch.overrides import TorchFunctionMode
    rows = []

    class Placement(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            output = func(*args, **(kwargs or {}))
            index = len(rows)
            try:
                from runtime.worker import tensors
                inputs = tensors(args)
                outputs = tensors(output)
            except Exception:
                inputs, outputs = [], []
            rows.append({
                'index': index,
                'op': getattr(func, '__name__', str(func)),
                'inputs': [str(t.device) for t in inputs],
                'device_input': any(t.device == adapter.device for t in inputs),
                'outputs': [str(t.device) for t in outputs],
                'device_output': bool(outputs) and all(t.device == adapter.device for t in outputs),
            })
            return output

    target_error = None
    try:
        with Placement():
            yield
    except BaseException as exc:
        target_error = exc
        raise
    finally:
        try:
            result = {'protocol': 'cambricon-dispatch-placement-v1',
                      'status': 'partial',
                      'target_cpu_fallback': any(
                          r['device_input'] and any(d == 'cpu' for d in r['outputs'])
                          for r in rows),
                      'operations': rows,
                      'computations': [],
                      'missing_device_computations': [],
                      'mode': 'torch-function passthrough',
                      'reason': 'kernel rows exist on torch_mlu traces (kineto PrivateUse1); per-op kernel attribution not claimed by this capture'}
            if result['target_cpu_fallback']:
                result.update(status='failed',
                              reason='device-input dispatch transferred data or returned a tensor on CPU')
            if target_error is not None:
                result.update(status='partial', reason='target raised ' + type(target_error).__name__)
            write(root / ('route-' + name + '-dispatch.json'), result)
            observer.dispatch[name] = result
        except Exception as exc:
            write(root / ('route-' + name + '-capture-error.json'),
                  {'type': type(exc).__name__, 'error': str(exc),
                   'target_error_preserved': target_error is not None})
            if target_error is None:
                raise
