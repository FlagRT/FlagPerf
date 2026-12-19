# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Strict MLU host launch / flow / device kernel correlation.

torch_mlu emits real kineto device rows for PrivateUse1 (unlike torch-br):
``cnInvokeKernel`` runtime rows carry the kernel-launch correlation, an
``ac2g`` 's' flow starts at the launch timestamp on the host thread, and the
device ``kernel`` row consumes an 'f' flow at its own timestamp on the device
pid. A ``cnrtSyncDevice`` runtime row emits only an 'f' flow (no kernel), so
gating host launches on the presence of an 's' flow at their exact timestamp
excludes sync/completion rows without a name allowlist. The same structure
was probed on torch_mlu 1.32.2 / CNRT 7.7.3 (2026-12-15, HWJ_0).

Device timestamps are never compared with host timestamps, and CUDA-shaped
occupancy fields are not promoted.
"""
from decimal import Decimal
from collections import defaultdict


def number(value):
    if isinstance(value, bool):
        raise ValueError('boolean timestamp')
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError('non-finite timestamp')
    return result


def union_duration(intervals):
    end = None
    total = Decimal(0)
    for lo, hi in sorted(intervals):
        total += max(Decimal(0), hi - max(lo, end if end is not None else lo))
        end = max(hi, end if end is not None else hi)
    return float(total)


def is_host_launch(event):
    """A launch is a runtime row whose correlation carries an 's' ac2g flow.

    ``cnInvokeKernel`` rows are the kernel-launch API; CNNL op calls and
    ``cnrtSyncDevice`` rows emit 'f' flows instead, so the flow-source gate
    selects launches by evidence rather than a name allowlist.
    """
    return (event.get('cat') == 'privateuse1_runtime'
            and type(event.get('args', {}).get('correlation')) is int)


def analyze_events(events, device=0, *, count=5, marker='operation_target_'):
    """Require host launch + 's' ac2g flow + correlated device kernel per call.

    Host windows select host launches only. Device timestamps are never compared
    with host timestamps, and CUDA-shaped occupancy fields are not promoted.
    """
    partial = lambda reason: {'status': 'partial', 'reason': reason, 'kernel_count': None}
    try:
        if not isinstance(events, list) or any(not isinstance(e, dict) for e in events):
            return partial('traceEvents must be a list of event objects')
        ranges = []
        for i in range(count):
            matches = [e for e in events if e.get('ph') == 'X' and e.get('cat') == 'user_annotation'
                       and e.get('name') == marker + str(i)]
            if len(matches) != 1:
                return partial('missing or ambiguous target window ' + str(i))
            r = matches[0]
            ranges.append((r, number(r['ts']), number(r['ts']) + number(r['dur'])))
        device_flows = defaultdict(list)
        for e in events:
            if e.get('ph') in ('s', 'f') and e.get('cat') == 'ac2g':
                device_flows[(e.get('ph'), e.get('id'), e.get('pid'), e.get('tid'))].append(e)
        launches = {}
        for e in events:
            if e.get('ph') != 'X' or not is_host_launch(e):
                continue
            lo = number(e['ts']); duration = number(e['dur']); hi = lo + duration
            if duration <= 0:
                return partial('invalid host launch duration')
            corr = e.get('args', {}).get('correlation')
            if corr in launches:
                return partial('missing or ambiguous launch correlation')
            flows = [f for f in device_flows[('s', corr, e.get('pid'), e.get('tid'))]
                     if number(f['ts']) == lo]
            if len(flows) != 1:
                continue  # not a kernel-launch row (sync/completion rows carry 'f' flows)
            matches = [i for i, (r, a, b) in enumerate(ranges)
                       if (e.get('pid'), e.get('tid')) == (r.get('pid'), r.get('tid')) and a <= lo <= hi <= b]
            if len(matches) != 1:
                return partial('launch outside a unique target range')
            launches[corr] = (matches[0], e)
        kernels = []
        seen = set()
        for e in events:
            if e.get('ph') != 'X' or e.get('cat') != 'kernel':
                continue
            args = e.get('args', {}); corr = args.get('correlation')
            if type(corr) is not int or corr not in launches or type(args.get('device')) is not int or args.get('device') != device:
                return partial('unattributed kernel or wrong device')
            lo = number(e['ts']); dur = number(e['dur'])
            if dur <= 0:
                return partial('invalid kernel duration')
            flows = [f for f in device_flows[('f', corr, e.get('pid'), e.get('tid'))]
                     if number(f['ts']) == lo]
            if len(flows) != 1:
                return partial('missing or ambiguous host-to-device flow destination')
            key = (corr, e.get('pid'), e.get('tid'), lo)
            if key in seen:
                return partial('duplicate correlated device event')
            seen.add(key)
            call, host = launches[corr]
            kernels.append({'name': e.get('name'), 'call': call, 'start': lo, 'duration': dur,
                            'correlation': corr, 'device': device, 'stream': args.get('stream'),
                            'pid': e.get('pid'), 'tid': e.get('tid')})
        observed_calls = {k['call'] for k in kernels}
        observed_correlations = {k['correlation'] for k in kernels}
        if observed_calls != set(range(count)) or observed_correlations != set(launches):
            result = partial('not every target call and launch has a correlated device kernel')
            result['expected_calls'] = list(range(count))
            result['observed_calls'] = sorted(observed_calls)
            result['missing_calls'] = sorted(set(range(count)) - observed_calls)
            result['expected_correlations'] = sorted(launches)
            result['observed_correlations'] = sorted(observed_correlations)
            result['missing_correlations'] = sorted(set(launches) - observed_correlations)
            result['launches_without_device_kernel'] = [
                {'call': launches[corr][0], 'correlation': corr}
                for corr in sorted(set(launches) - observed_correlations)]
            return result
        origin = min(k['start'] for k in kernels)
        calls = []
        for i in range(count):
            kk = [k for k in kernels if k['call'] == i]
            spans = [(k['start'], k['start'] + k['duration']) for k in kk]
            calls.append({'kernel_count': len(kk), 'kernel_sum_us': float(sum(k['duration'] for k in kk)),
                          'device_union_us': union_duration(spans),
                          'device_span_us': float(max(b for a, b in spans) - min(a for a, b in spans))})
        for k in kernels:
            k['ts_us'] = float(k.pop('start') - origin)
            k['duration_us'] = float(k.pop('duration'))
        return {'status': 'measured', 'kernel_count': len(kernels), 'calls': calls, 'kernels': kernels,
                'clock_origin_us': str(origin), 'timestamp_scope': 'device microseconds relative to clock_origin_us',
                'boundary': 'MLU kernel events joined by correlation and ac2g flow; not proof of all semantic components or absence of CPU fallback',
                'discarded_fields': 'CUDA-compatible grid/block/occupancy metadata is not validated for MLU and is not a hardware counter result'}
    except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError) as exc:
        return partial('invalid trace: ' + str(exc))
