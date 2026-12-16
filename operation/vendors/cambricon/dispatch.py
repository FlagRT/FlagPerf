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

from runtime.evidence import write
from .trace import analyze_events, is_host_launch, number

# These operators only construct metadata/aliases; copy/allocation never qualifies
# as target computation. Any unrecognized device operation requires a real kernel.
# TorchFunctionMode records short op names ('abs', 'mm'); the ::-split normalizes
# either spelling ('aten::view' and 'view' both compare as 'view').
METADATA = {'view', '_unsafe_view', 'reshape', 'detach', 'alias', 'as_strided',
            'transpose', 't', 'expand', 'squeeze', 'unsqueeze', 'slice', 'select',
            'permute', 'lift_fresh', '_has_same_storage_numel'}
PREPARATION = {'empty', 'empty_like', 'empty_strided', 'new_empty', 'copy_',
               '_to_copy', 'clone', 'to', 'zeros', 'zero_'}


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
        computations = []
        missing = []
        for row in rows:
            op = row['op'].partition('::')[-1]
            if not row.get('device_input') or op in METADATA | PREPARATION:
                continue
            if not row.get('device_output'):
                missing.append(row['index'])
                continue
            marks = [e for e in events if e.get('ph') == 'X' and e.get('cat') == 'user_annotation'
                     and e.get('name') == 'mlu_dispatch_' + str(row['index'])]
            if len(marks) != 1:
                missing.append(row['index'])
                continue
            mark = marks[0]
            lo = number(mark['ts']); hi = lo + number(mark['dur'])
            launches = [e for e in events if e.get('ph') == 'X' and is_host_launch(e)
                        and (e.get('pid'), e.get('tid')) == (mark.get('pid'), mark.get('tid'))
                        and lo <= number(e['ts']) <= number(e['ts']) + number(e['dur']) <= hi
                        and e.get('args', {}).get('correlation') in kernel_corr]
            if not launches:
                missing.append(row['index'])
                continue
            computations.append({'index': row['index'], 'op': row['op'],
                                 'correlations': [e['args']['correlation'] for e in launches]})
        preparation = set()
        for row in rows:
            if row['op'].partition('::')[-1] not in PREPARATION:
                continue
            marks = [e for e in events if e.get('ph') == 'X' and e.get('cat') == 'user_annotation'
                     and e.get('name') == 'mlu_dispatch_' + str(row['index'])]
            if len(marks) != 1:
                continue
            mark = marks[0]; lo = number(mark['ts']); hi = lo + number(mark['dur'])
            preparation.update(e.get('args', {}).get('correlation') for e in events
                               if e.get('ph') == 'X' and is_host_launch(e)
                               and (e.get('pid'), e.get('tid')) == (mark.get('pid'), mark.get('tid'))
                               and lo <= number(e['ts']) <= number(e['ts']) + number(e['dur']) <= hi)
        result['computations'] = computations
        result['missing_device_computations'] = missing
        covered = {corr for row in computations for corr in row['correlations']}
        unattributed = kernel_corr - covered - preparation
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
            row = {'index': index, 'op': getattr(func, '__name__', str(func)),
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
