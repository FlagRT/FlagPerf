# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
# Licensed under the Apache License, Version 2.0.
"""Read Kineto training windows. Durations in Chrome traces are microseconds."""
from bisect import bisect_right
from collections import defaultdict
from decimal import Decimal
import re

from flagprof.intervals import interval_stats


def percent(value, total):
    return 100 * value / total if total and value is not None else None


def overlap(streams, start, end):
    def union(parts):
        return interval_stats(sorted(parts), start, end)['union_ns']

    stats = {name + '_ns': union(streams.get(name, []))
             for name in ('compute', 'comm', 'copy', 'wait', 'unknown')}
    c, m = stats['compute_ns'], stats['comm_ns']
    both = c + m - union(streams.get('compute', []) + streams.get('comm', []))
    return dict(stats, overlap_ns=both, exposed_comm_ns=m - both,
                hidden_pct=percent(both, m), overlap_pct=percent(both, end - start),
                compute_pct=percent(c, end - start), comm_pct=percent(m, end - start))


def _kind(event):
    cat = event.get('cat', '').lower()
    name = event['name'].lower()
    if cat in ('gpu_memset', 'gpu_memcpy', 'mlu_memcpy', 'mlu_memset'):
        return 'copy'
    if cat != 'kernel':
        return None
    task = event.get('args', {}).get('Task Type', '')
    if task.startswith(('MEMCPY', 'MEMSET')):
        return 'copy'
    if 'wait' in name or 'barrier' in name:
        return 'wait'
    if re.search(r'nccl|cncl|hccl|xccl|bccl|bkcl|sccl|h[gp]ccl|all_?reduce|'
                 r'reduce_?scatter|all_?gather|all_?to_?all', name):
        return 'comm'
    if 'memcpy' in name or 'memset' in name:
        return 'copy'
    if task and not task.startswith('KERNEL_'):
        return 'unknown'
    return 'compute' if name and name not in ('unknown', '<unknown>') else 'unknown'


def _ns(value):
    # CANN emits decimal strings at epoch scale. A float loses sub-us digits.
    if isinstance(value, str):
        if not re.fullmatch(r'-?[0-9]{1,20}(?:[.][0-9]{1,8})?', value):
            raise ValueError('invalid trace timestamp')
        value = Decimal(value)
    return round(value * 1000)


def _span(e):
    t = _ns(e['ts'])
    d = _ns(e['dur'])
    if d < 0:
        raise ValueError('negative trace duration')
    return t, t + d


def _external(e):
    args = e.get('args', {})
    return args.get('External id', args.get('External Id'))


def _ascend_events(events, hardware):
    """Join torch_to_npu flow endpoints by track and exact time, never proximity."""
    labels = defaultdict(set)
    sources, targets = defaultdict(set), defaultdict(set)
    calls, tasks = defaultdict(list), defaultdict(list)

    def point(e):
        return e['pid'], e['tid'], _ns(e['ts'])

    for index, e in enumerate(events):
        args = e.get('args', {})
        if e['ph'] == 'M' and e['name'] == 'process_labels':
            match = re.fullmatch(r'NPU (\d+)', args.get('labels', ''))
            if match:
                labels[e['pid']].add(int(match[1]))
        elif e.get('cat') == 'async_npu' and e.get('name') == 'torch_to_npu':
            if e['ph'] == 's':
                sources[e['id']].add(point(e))
            elif e['ph'] == 'f':
                targets[point(e)].add(e['id'])
        elif e['ph'] == 'X' and e.get('cat') == 'cpu_op':
            calls[point(e)].append(index)
        elif e['ph'] == 'X' and e['pid'] in hardware and 'Task Type' in args:
            tasks[point(e)].append(index)

    result = list(events)
    for key, indices in tasks.items():
        pid = key[0]
        device = next(iter(labels[pid])) if len(labels[pid]) == 1 else None
        flows = targets[key]
        origin = sources[next(iter(flows))] if len(flows) == 1 else ()
        matches = calls[next(iter(origin))] if len(origin) == 1 else ()
        link = {}
        if len(indices) == len(matches) == 1:
            index = matches[0]
            cpu = events[index]
            link = {'External id': ('ascend', index)}
            result[index] = dict(cpu, args={**cpu.get('args', {}), **link})
        for index in indices:
            task = events[index]
            args = dict(task['args'], device=device, **link)
            result[index] = dict(task, cat='kernel', args=args)
    return result


def analyze(events, expected, device, *, partial=False):
    """Attribute launches by identity, and compute busy time separately by local clock.

    A kernel may run after its launching step. Work belongs to its owner;
    occupancy belongs to each step intersecting it, including carry-in.
    """
    if not isinstance(events, (list, tuple)):
        events = list(events)
    hardware = {e['pid'] for e in events if e.get('ph') == 'M' and
                e.get('name') == 'process_name' and e.get('args', {}).get('name') == 'Ascend Hardware'}
    if hardware:
        events = _ascend_events(events, hardware)
    markers, threads = {}, defaultdict(list)
    owners, launches = defaultdict(set), defaultdict(set)
    kernels, seen = [], set()
    features = set()
    for event in events:
        name = event.get('name', '')
        cat = event.get('cat', '')
        if name == '[memory]':
            features.add('profile_memory')
        if cat == 'python_function':
            features.add('with_stack')
        if event.get('ph') != 'X':
            continue
        args = event.get('args', {})
        external = _external(event)
        if name.startswith('flagprof.update/') and cat in ('user_annotation', 'cpu_op'):
            step = int(name.split('/')[-1])
            if step in markers:
                raise ValueError('duplicate update marker')
            markers[step] = _span(event)
        elif cat == 'cpu_op':
            if 'Input Dims' in args:
                features.add('record_shapes')
            a, b = _span(event)
            thread = event['pid'], event['tid']
            key = (thread, a, b, external, name)
            if external is not None and key in seen:
                continue
            seen.add(key)
            threads[thread].append((a, b, name, external, args.get('Input Dims')))
        elif cat.endswith('_runtime') or cat.endswith('_driver'):
            if external is not None and 'correlation' in args:
                launches[args['correlation']].add(external)
        else:
            kind = _kind(event)
            if kind:
                kernels.append((event, kind))

    if sorted(markers) != expected:
        raise ValueError('trace update markers differ from committed steps')
    spans = [markers[s] for s in expected]
    if any(a >= b or (i and spans[i-1][1] > a) for i, (a, b) in enumerate(spans)):
        raise ValueError('invalid or overlapping update markers')
    starts = [a for a, b in spans]
    rows = {}

    def bucket(name, shape=None):
        key = name, str(shape) if shape is not None else None
        return rows.setdefault(key, dict(name=name, shapes=key[1], calls=0, cpu_self_ns=0,
                                         cpu_total_ns=0, device_events=0, device_work_ns=0))

    outside_ids = set()
    outside = 0
    for calls in threads.values():
        stack = []
        for a, b, name, ext, shape in sorted(calls, key=lambda x: (x[0], -x[1])):
            i = bisect_right(starts, a) - 1
            if i < 0 or a >= spans[i][1] or b > spans[i][1]:
                outside += 1
                if ext is not None:
                    outside_ids.add(ext)
                    owners[ext].add(None)
                continue
            row = bucket(name, shape)
            row['calls'] += 1
            row['cpu_total_ns'] += b - a
            row['cpu_self_ns'] += b - a
            if ext is not None:
                owners[ext].add((name, row['shapes'], i, a, b, thread))
            # Children arrive by start time. Subtract their union once, even
            # for overlapping siblings. Never subtract work on another thread.
            while stack and (stack[-1][0] <= a or stack[-1][0] < b):
                stack.pop()
            if stack:
                parent = stack[-1]
                parent[1]['cpu_self_ns'] -= max(0, b - max(a, parent[2]))
                parent[2] = max(b, parent[2])
            stack.append([b, row, a])

    streams = [defaultdict(list) for _ in expected]
    unmapped = clipped_out = duplicate = excluded = 0
    device_seen = set()
    for e, kind in kernels:
        a, b = _span(e)
        args = e.get('args', {})
        corr = args.get('correlation')
        if corr is not None:
            identity = (e.get('pid'), e.get('tid'), a, b, corr, e['name'], args.get('device'))
            if identity in device_seen:
                duplicate += 1
                continue
            device_seen.add(identity)
        ext = _external(e)
        links = set(launches.get(corr, ()))
        if ext is not None:
            links.add(ext)
        identities = owners.get(next(iter(links)), ()) if len(links) == 1 else ()
        owner = next(iter(identities)) if len(identities) == 1 else None
        # A partial trace may include kernels launched by the unfinished update.
        # Do not charge them to the committed updates, even in the denominator.
        if partial and not owner and (links & outside_ids or a >= spans[-1][1]):
            excluded += 1
            continue
        row = rows[owner[:2]] if owner else bucket('[unattributed]')
        row['device_events'] += 1
        row['device_work_ns'] += b - a
        if device is None or str(args.get('device')) != str(device):
            unmapped += 1
            continue
        covered = 0
        for i in range(max(0, bisect_right(starts, a) - 1), len(spans)):
            left, right = spans[i]
            if b <= left:
                break
            if a < right and b > left:
                streams[i][kind].append((a, b))
                covered += min(b, right) - max(a, left)
        clipped_out += b - a - covered

    steps = []
    for step, (a, b), stream in zip(expected, spans, streams):
        stats = dict(step=step, step_ns=b-a, status='ok')
        if unmapped or not stream:
            stats['status'] = 'device_identity_mismatch' if unmapped else 'no_local_device_intersection'
            stats.update({key: None for key in overlap({}, a, b)})
        else:
            stats.update(overlap(stream, a, b))
        steps.append(stats)
    return dict(operators=list(rows.values()), steps=steps, observed=sorted(features),
                excluded_partial_events=excluded, outside_cpu_calls=outside, unverified_device_events=unmapped,
                outside_device_work_ns=clipped_out, duplicate_device_events=duplicate)
