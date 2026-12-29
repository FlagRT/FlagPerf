# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
# Licensed under the Apache License, Version 2.0.
"""Export per-rank training tables or an existing perf.op result without torch."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median

from .profile_trace import analyze, percent


def _load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _trace(path):
    """Kineto can emit invalid bytes in a Python frame label on Windows.

    Only replace a damaged optional stack label. Never repair timing, IDs,
    operators, or the original file; fail closed on other invalid JSON.
    """
    raw = path.read_bytes()
    try:
        return json.loads(raw.decode('utf-8-sig')), 0
    except (UnicodeDecodeError, json.JSONDecodeError):
        damaged = 0

        def repair(match):
            nonlocal damaged
            try:
                json.loads(match[2].decode('utf8'))
                return match[0]
            except (UnicodeDecodeError, json.JSONDecodeError):
                damaged += 1
                return match[1] + b'"[invalid python frame]"'

        cleaned = re.sub(rb'("cat"\s*:\s*"python_function"\s*,\s*"name"\s*:\s*)'
                         rb'("[^\r\n]*?")(?=\s*,\s*"pid"\s*:)', repair, raw)
        if not damaged:
            raise
        return json.loads(cleaned.decode('utf-8-sig')), damaged


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')


def _csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def _tables(folder, rows, legacy=False):
    folder.mkdir(parents=True, exist_ok=True)
    cpu = 'host_ns' if legacy else 'cpu_self_ns'
    device = 'device_work_ns'
    for key, label in ((cpu, 'cpu'), (device, 'device')):
        total = sum(row.get(key) or 0 for row in rows)
        for row in rows:
            value = row.get(key)
            row[label + '_ms'] = None if value is None else value / 1e6
            row[label + '_pct'] = percent(value, total)
    for key, label in ((cpu, 'cpu'), (device, 'device')):
        ordered = sorted(rows, key=lambda r: (r.get(key) is None, -(r.get(key) or 0)))
        _csv(folder / (label + '.csv'), ordered)
    _write(folder / 'operators.json', rows)
    return rows


def legacy_report(result, folder):
    data = _load(result)['results']['perf.op']['data']
    rows = [{k: v for k, v in item.items() if k not in ('owner', 'owner_samples', 'evidence')}
            for item in data]
    return _tables(folder, rows, True)


def render_rank(folder):
    meta = _load(folder / 'manifest.json')
    summary = dict(schema='training.rank/1', steps=[], coverage=[], state=meta['state'])
    totals = {}
    for window in meta['windows']:
        if not window['steps'] or 'trace' not in window:
            continue
        source = (folder / window['trace']).resolve()
        if folder.resolve() not in source.parents:
            raise ValueError('trace outside rank directory')
        trace, damaged = _trace(source)
        events = trace['traceEvents'] if isinstance(trace, dict) else trace
        if window['state'] != 'complete':
            # An unfinished marker can close during __exit__, without step().
            events = [e for e in events if e.get('name') != 'flagprof.update/%d' % meta['next_step']]
        report = analyze(events, window['steps'], meta.get('device'),
                         partial=window['state'] != 'complete')
        summary['steps'].extend(report.pop('steps'))
        for row in report.pop('operators'):
            key = row['name'], row['shapes']
            if key not in totals:
                totals[key] = row
            else:
                for field in ('calls', 'cpu_self_ns', 'cpu_total_ns', 'device_events', 'device_work_ns'):
                    totals[key][field] += row[field]
        report['invalid_python_frames'] = damaged
        report['start'] = window['start']
        report['requested_not_observed'] = [key for key, on in meta['requested'].items()
                                            if on and key not in report['observed']]
        summary['coverage'].append(report)
    rows = list(totals.values())
    count = sum(r['device_events'] for r in rows)
    unknown = totals.get(('[unattributed]', None), {}).get('device_events', 0)
    summary.update(device_events=count, unattributed_events=unknown,
                   attributed_pct=percent(count - unknown, count),
                   device_status='unavailable' if not count else 'partial' if unknown else 'attributed')
    for row in rows:
        if not row['calls']:
            row.update(calls=None, cpu_self_ns=None, cpu_total_ns=None)
        if not row['device_events']:
            row.update(device_work_ns=None)
    _tables(folder, rows)
    _write(folder / 'summary.json', summary)
    return summary


def group_report(folder):
    paths = sorted(folder.glob('rank-*/manifest.json'))
    if not paths:
        raise ValueError('no rank manifests')
    metas = [_load(p) for p in paths]
    first = metas[0]
    world = first['world_size']
    if sorted(m['rank'] for m in metas) != list(range(world)):
        raise ValueError('missing or duplicate rank')
    if world > 1 and not first['group_id']:
        raise ValueError('missing group_id')
    seen, steps = set(), {}
    from .capture import schedule
    plan = schedule(**first['schedule'])
    expected = []
    start = plan.start
    while start < plan.stop:
        if start >= first['initial_step']:
            expected.append((start, min(start + plan.active, plan.stop)))
        if not plan.period:
            break
        start += plan.period
    for path, m in zip(paths, metas):
        for key in ('schema', 'group_id', 'world_size', 'attempt', 'requested', 'schedule', 'vendor', 'initial_step'):
            if m[key] != first[key]:
                raise ValueError('inconsistent ' + key)
        if m['state'] != 'complete' or path.parent.name != 'rank-%d' % m['rank']:
            raise ValueError('incomplete or misplaced capture')
        if [(w['start'], w['end']) for w in m['windows']] != expected or any(
                w['state'] != 'complete' or not w.get('trace') or w['steps'] != list(range(w['start'], w['end']))
                for w in m['windows']):
            raise ValueError('missing or incomplete window')
        if m['vendor'] != 'cpu':
            identity = m.get('device_uuid') or (m['host'], m['device'])
            if identity in seen:
                raise ValueError('duplicate device binding')
            seen.add(identity)
        report = render_rank(path.parent)
        for row in report['steps']:
            group = steps.setdefault(row['step'], {})
            if m['rank'] in group:
                raise ValueError('duplicate rank step')
            group[m['rank']] = dict(row, rank=m['rank'], device=m.get('device'))
    result = []
    for step, group in sorted(steps.items()):
        if len(group) != world:
            raise ValueError('missing rank for step %d' % step)
        center = median(row['step_ns'] for row in group.values())
        for rank in sorted(group):
            row = group[rank]
            row['step_vs_median_pct'] = percent(row['step_ns'] - center, center)
            result.append(row)
    if not result:
        raise ValueError('no completed steps')
    _csv(folder / 'steps.csv', result)
    _write(folder / 'steps.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, help='capture root or legacy result.json')
    parser.add_argument('--out', type=Path, help='output directory for legacy result.json')
    args = parser.parse_args()
    if args.path.is_file() and args.out:
        legacy_report(args.path, args.out)
    elif args.path.is_dir() and not args.out:
        group_report(args.path)
    else:
        parser.error('supply a capture directory, or result.json --out DIR')


if __name__ == '__main__':
    main()
