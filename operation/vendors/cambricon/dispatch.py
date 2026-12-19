# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Observe torch-API calls in an isolated probe and correlate them to MLU kernels.

torch_mlu emits real kineto device rows for PrivateUse1 (kernel rows, ac2g
flows, ``cnInvokeKernel`` launch rows), so the capture joins each recorded
torch-API call to its own correlated device kernels — placement evidence plus
per-op kernel attribution. The capture uses TorchFunctionMode (TorchDispatchMode
bypasses autograd on this stack and breaks backward probes); kernel-level
attribution comes from the kineto correlation, not from the function mode.
"""
from contextlib import contextmanager
import re

from runtime.evidence import write
from .trace import analyze_events, is_host_launch, number

# These operators only construct metadata/aliases; copy/allocation never qualifies
# as target computation. Any unrecognized device operation requires a real kernel.
# TorchFunctionMode records short op names ('abs', 'mm'); the ::-split normalizes
# either spelling ('aten::view' and 'view' both compare as 'view').
METADATA = {'view', '_unsafe_view', 'reshape', 'detach', 'alias', 'as_strided',
            'transpose', 't', 'expand', 'squeeze', 'unsqueeze', 'slice', 'select',
            'permute', 'lift_fresh', '_has_same_storage_numel', 'numel', 'size', 'stride',
            'get.requires_grad', 'get.shape', 'get.dtype', 'get.device'}
PREPARATION = {'empty', 'empty_like', 'empty_strided', 'new_empty', 'copy_',
               '_to_copy', 'clone', 'to', 'zeros', 'zero_', 'zeros_like', 'fill_', 'contiguous',
               'new_zeros', 'copy', 'resize_', 'ones', 'ones_like'}
PREPARATION_KERNEL = re.compile(r'copy|memset|memmove|memcpy|fill[_:]|fillkernel|zero[_:]|castkernel', re.I)


def _contains(window, launch):
    if (window.get('pid'), window.get('tid')) != (launch.get('pid'), launch.get('tid')):
        return False
    start, ts = number(window['ts']), number(launch['ts'])
    return start <= ts <= ts + number(launch['dur']) <= start + number(window['dur'])


def _operation_name(func):
    name = getattr(func, '__name__', str(func))
    if name == '__get__':
        # Only explicitly recognized descriptor reads are metadata. Other
        # properties may execute device work and still need a kernel.
        return 'get.' + getattr(getattr(func, '__self__', None), '__name__', 'unknown')
    return name


def analyze_dispatch(events, rows, device=0, name='first', *, case=None, dtype=None):
    """Join each non-metadata device computation to its own host marker and kernel.

    A copy kernel, mere output placement or another thread's nearby launch cannot
    substitute for the selected device computation. CPU-only host bookkeeping is
    recorded separately, not interpreted as device work.
    """
    marker = 'mlu_target_' + name + '_'
    result = {'protocol': 'mlu-dispatch-correlation-v1', 'status': 'partial',
              'target_cpu_fallback': False, 'operations': rows, 'computations': [],
              'reason': 'no complete device computation evidence'}
    try:
        if not isinstance(rows, list) or not rows:
            return result
        if any(not isinstance(row, dict) or type(row.get('index')) is not int or row.get('index') != i
               or not isinstance(row.get('op'), str)
               or any(type(row.get(k)) is not bool for k in ('device_input', 'device_output', 'cpu_transfer'))
               for i, row in enumerate(rows)):
            return result
        result['target_cpu_fallback'] = any(row.get('cpu_transfer') for row in rows)
        if result['target_cpu_fallback']:
            result.update(status='failed', reason='device-input dispatch transferred data or returned a tensor on CPU')
            return result
        timeline = analyze_events(events, device, count=1, marker=marker)
        result['timeline'] = timeline
        if timeline['status'] != 'measured':
            result['reason'] = timeline.get('reason')
            return result
        kernel_corr = {k['correlation'] for k in timeline['kernels']}
        markers = {}
        prep_windows = []
        for event in events:
            if event.get('ph') != 'X':
                continue
            label = event.get('name', '')
            if event.get('cat') == 'user_annotation':
                markers.setdefault(label, []).append(event)
            elif event.get('cat') == 'cpu_op' and label.rpartition('::')[-1].split('.')[0] in PREPARATION:
                prep_windows.append(event)
        targets = []
        for row in rows:
            marks = markers.get('mlu_dispatch_' + str(row['index']), [])
            if row['op'].rpartition('::')[-1] in METADATA | PREPARATION:
                prep_windows.extend(marks)
            elif row['device_input']:
                targets.append((row, marks))

        # Kineto may expose a nested aten::copy_ only in the CPU trace, even
        # when TorchFunctionMode records just the outer matrix multiplication.
        compute_corr = {k['correlation'] for k in timeline['kernels']
                        if k['name'] and not PREPARATION_KERNEL.search(k['name'])}
        preparation = kernel_corr - compute_corr
        launches = []
        for event in events:
            if event.get('ph') != 'X' or not is_host_launch(event):
                continue
            corr = event['args']['correlation']
            if corr not in compute_corr:
                continue
            if any(_contains(w, event) for w in prep_windows):
                preparation.add(corr)
            else:
                launches.append(event)
        computations, missing = [], []
        claimed = set()
        for row, marks in targets:
            correlations = [e['args']['correlation'] for e in launches
                            if len(marks) == 1 and _contains(marks[0], e)]
            if not row['device_output'] or not correlations or claimed.intersection(correlations):
                missing.append(row['index'])
                continue
            claimed.update(correlations)
            computations.append({'index': row['index'], 'op': row['op'], 'correlations': correlations})
        result['preparation_correlations'] = sorted(preparation)
        result['computations'] = computations
        result['missing_device_computations'] = missing
        unattributed = kernel_corr - claimed - preparation
        result['unattributed_computation_correlations'] = sorted(unattributed)
        if computations and not missing and not unattributed:
            result.update(status='passed', reason=None)
        elif unattributed:
            result['reason'] = 'device kernels outside observed computation or preparation windows'
        elif missing:
            result['reason'] = 'one or more device computations lacks an attributed kernel or device output'
        return result
    except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError) as exc:
        result.update(status='partial', reason='invalid dispatch evidence: ' + str(exc))
        return result


@contextmanager
def capture(root, adapter, observer, name):
    import torch
    from torch.overrides import TorchFunctionMode
    from runtime.worker import tensors
    rows = []

    class Placement(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            values = tensors((args, kwargs))
            index = len(rows)
            with torch.profiler.record_function('mlu_dispatch_' + str(index)):
                output = func(*args, **(kwargs or {}))
            row = {'index': index, 'op': _operation_name(func),
                   'inputs': [str(t.device) for t in values],
                   'device_input': any(t.device == adapter.device for t in values)}
            outputs = tensors(output)
            row.update(outputs=[str(t.device) for t in outputs],
                       device_output=bool(outputs) and all(t.device == adapter.device for t in outputs),
                       cpu_transfer=row['device_input'] and any(t.device.type == 'cpu' for t in outputs))
            rows.append(row)
            return output

    target_error = None
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.PrivateUse1],
                                    record_shapes=True) as profiler:
            with torch.profiler.record_function('mlu_target_' + name + '_0'), Placement():
                yield
    except BaseException as exc:
        target_error = exc
        raise
    finally:
        # Keep original target failures, and retain the attempted trace when the
        # exporter is usable. An evidence error must never replace that failure.
        try:
            path = root / ('route-' + name + '-trace.json')
            profiler.export_chrome_trace(str(path))
            import json
            result = analyze_dispatch(json.loads(path.read_text()).get('traceEvents', []),
                                      rows, adapter.device.index, name,
                                      case=observer.case, dtype=observer.dtype)
            if target_error is not None:
                result.update(status='partial', reason='target raised ' + type(target_error).__name__)
            result.update(trace=path.name, trace_sha256=__import__('hashlib').sha256(path.read_bytes()).hexdigest())
            write(root / ('route-' + name + '-dispatch.json'), result)
            observer.dispatch[name] = result
        except Exception as exc:
            write(root / ('route-' + name + '-capture-error.json'),
                  {'type': type(exc).__name__, 'error': str(exc),
                   'target_error_preserved': target_error is not None})
            if target_error is None:
                raise
