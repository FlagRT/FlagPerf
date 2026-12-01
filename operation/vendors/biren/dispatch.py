"""Observe ATen calls in an isolated probe without replacing operator implementations.

torch-br does not emit kineto device events for the PrivateUse1 backend, so
unlike the PPU adapter this capture records placement rows (device input,
device output, CPU transfer) and a CPU-side chrome trace; it does not claim
host-launch to device-kernel correlation.
"""
from contextlib import contextmanager

from runtime.evidence import write, sha


@contextmanager
def capture(root, adapter, observer, name):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from runtime.worker import tensors
    rows = []
    class Audit(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            values = tensors((args, kwargs))
            index = len(rows)
            row = {'index': index, 'op': func._schema.name, 'overload': func._schema.overload_name,
                   'inputs': [str(t.device) for t in values],
                   'device_input': any(t.device == adapter.device for t in values)}
            rows.append(row)
            output = func(*args, **kwargs)
            outputs = tensors(output)
            row.update(outputs=[str(t.device) for t in outputs],
                       device_output=bool(outputs) and all(t.device == adapter.device for t in outputs),
                       cpu_transfer=row['device_input'] and any(t.device.type == 'cpu' for t in outputs))
            return output
    target_error = None
    try:
        with Audit():
            yield
    except BaseException as exc:
        target_error = exc
        raise
    finally:
        try:
            result = {'protocol': 'biren-dispatch-placement-v1',
                      'status': 'partial',
                      'target_cpu_fallback': any(row.get('cpu_transfer') for row in rows),
                      'operations': rows,
                      'computations': [],
                      'missing_device_computations': [],
                      'reason': 'placement rows only; kineto device events unavailable on torch-br PrivateUse1'}
            if any(row.get('cpu_transfer') for row in rows):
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
