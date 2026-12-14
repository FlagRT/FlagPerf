#!/usr/bin/env python3
"""Container-side Biren BR166 Toolkit execution over the image's own libraries.

No PyTorch and no Base workload: computation points run the isolated
``measure_child.py`` subprocess against ``libsublas`` (sublasGemmEx FP32),
transfer/bandwidth/latency/P2P points run the same child against
``libsupa-runtime`` memory APIs, and capacity points query ``pybrml`` inside
the container with full identity joins. SUPA_VISIBLE_DEVICES addresses cards
by their local index among the mounted set, and every point re-verifies the
runtime's PCI bus id and the pybrml driver-order UUID join against the host
bindings before its record is accepted; any failed gate records the point as
failed and it never contributes a number.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[3]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE.parent))
from toolkits._common.biren.BR166.contract import (CASES, COMPUTE_CASES, TRANSFER_MODES,
    LATENCY_SIZES, MEMORY_MODES, P2P_VARIANTS,
    case_points, contract_record, layer_status, metric_from_record, target_name,
    validate_sample_record, validate_selection,
    PAYLOAD_MIB_RANGE, P2P_BYTES_RANGE, MATRIX_SIZE_RANGE, COMPUTE_SAMPLES_RANGE,
    TRANSFER_SAMPLES_RANGE, P2P_SAMPLES_RANGE, LATENCY_SAMPLES_RANGE)
from toolkits._common.biren.BR166.evidence import command, now, reference, sha256, write_json

LIB_SUPA_RUNTIME = Path('/usr/local/birensupa/sdk/latest/supa/lib/libsupa-runtime.so')
LIB_SUBLAS = Path('/usr/local/birensupa/sdk/latest/sublas/lib/libsublas.so')
SUBLAS_HEADERS = Path('/usr/local/birensupa/sdk/latest/sublas/include/sublas.h')
COMPUTE_CHILD = HERE / 'measure_child.py'
HEADER_CONSTANTS = (SUBLAS_HEADERS, Path('/usr/local/birensupa/sdk/latest/supa/include/device/supa_common_types.h'),
                    Path('/usr/local/birensupa/sdk/latest/supa/include/device/library_types.h'))


def validate_settings(settings):
    checks = (('payload_mib', PAYLOAD_MIB_RANGE), ('matrix_size', MATRIX_SIZE_RANGE),
              ('compute_samples', COMPUTE_SAMPLES_RANGE), ('transfer_samples', TRANSFER_SAMPLES_RANGE),
              ('latency_samples', LATENCY_SAMPLES_RANGE), ('p2p_samples', P2P_SAMPLES_RANGE))
    for key, (low, high) in checks:
        value = settings.get(key)
        if type(value) is not int or not low <= value <= high:
            raise ValueError('setting %s=%r outside contract range %s' % (key, value, (low, high)))
    p2p_bytes = settings.get('p2p_bytes')
    if type(p2p_bytes) is not int or not P2P_BYTES_RANGE[0] <= p2p_bytes <= P2P_BYTES_RANGE[1]:
        raise ValueError('setting p2p_bytes must be an int inside the contract range')
    for key in ('repeat', 'command_timeout', 'compute_timeout'):
        if type(settings.get(key)) is not int or settings[key] < 1:
            raise ValueError('setting %s missing or invalid' % key)
    if type(settings.get('warmup')) is not int or settings['warmup'] < 0:
        raise ValueError('setting warmup missing or invalid')
    return settings


def samples_for(case, point, settings):
    if case in COMPUTE_CASES:
        return settings['compute_samples'], settings['compute_timeout'], 1
    if 'latency' in case and point['mode'] in ('pageable-sync', 'pinned-async'):
        return settings['latency_samples'], settings['command_timeout'], 1
    if point['mode'] in ('pageable-sync', 'pinned-async'):
        return settings['transfer_samples'], settings['command_timeout'], 1
    if point['mode'] in ('d2d-runtime', 'd2d-scopy'):
        return settings['transfer_samples'], settings['command_timeout'], 2 if point['mode'] == 'd2d-scopy' else 1
    if point['mode'] in ('uni-write', 'uni-read', 'bi-write'):
        return settings['p2p_samples'], settings['command_timeout'], 1
    if point['mode'] == 'latency':
        return settings['p2p_samples'], settings['command_timeout'], 1
    if point['mode'] == 'capacity-query':
        return 1, settings['command_timeout'], 1
    raise ValueError('unroutable case/point: %s %s' % (case, point['mode']))


def run_point(root, case, point, repetition, prepared, settings, bindings):
    name = target_name(point, repetition)
    directory = root / 'cases' / case / name
    directory.mkdir(parents=True, exist_ok=False)
    involved = [bindings[point[k]] for k in ('source', 'destination') if k in point]
    result = {'schema_version': 1, 'target': name, 'point': point, 'repetition': repetition,
              'commands': [], 'metrics': [], 'status': 'failed', 'measurement_status': 'failed',
              'monitoring_status': 'pending-host-finalization', 'diagnosis_status': 'not-run',
              'sweep_scope': 'explicit physical cards/mode/payload; vendor library child processes',
              'duration_s': 0, 'bindings': involved}
    try:
        samples, timeout, multiplier = samples_for(case, point, settings)
        visible_slots = sorted(bindings.values(), key=lambda d: d['local_index'])
        spec = {'schema_version': 1, 'point': point, 'repetition': repetition, 'case': case,
                'repeat_count': settings['repeat'], 'matrix_size': settings['matrix_size'],
                'samples': samples, 'warmup': settings['warmup'],
                'minimum_seconds': float(settings.get('minimum_seconds', 0.0)),
                'payload_multiplier': multiplier, 'slots': visible_slots,
                'visible_slots': visible_slots,
                'point_kind': ('h2d' if case.startswith('interconnect-h2d') else
                               'd2h' if case.startswith('interconnect-d2h') else None)}
        spec_path, out_path = directory / 'child-spec.json', directory / 'child-record.json'
        write_json(spec_path, spec)
        argv = [sys.executable, str(COMPUTE_CHILD), '--spec', str(spec_path), '--output', str(out_path)]
        record = command(argv, directory, root, stem='measure', timeout=timeout)
        result['commands'].append(record)
        result['duration_s'] = record['duration_s']
        if record['returncode']:
            stderr = (root / record['stderr']['path']).read_text(errors='replace')
            child_error = ''
            if out_path.is_file():
                child_error = json.loads(out_path.read_text()).get('error', '')
            raise RuntimeError('measure child exited %d: %s %s'
                               % (record['returncode'], child_error, stderr.strip()[:400]))
        child = json.loads(out_path.read_text(encoding='utf-8'))
        if 'error' in child:
            raise RuntimeError('measure child failed: ' + child['error'])
        validate_sample_record(child, point, samples, slots=spec['slots'], visible_slots=spec['visible_slots'])
        result['measurement_window'] = {'started_monotonic_s': child['started_monotonic_ns'] / 1e9,
                                        'finished_monotonic_s': child['finished_monotonic_ns'] / 1e9,
                                        'role': 'capacity-query' if point['mode'] == 'capacity-query' else 'measurement'}
        result['tool_record'] = {k: v for k, v in child.items() if k != 'samples_ns'}
        if point['mode'] == 'capacity-query':
            write_json(directory / 'samples.json', {'samples_ns': child['samples_ns']})
            result['metrics'] = [{'field': 'Memory Usage/' + key, 'source': 'child-record.json',
                                  'source_kind': 'pybrml', 'value': value, 'unit': 'MiB', 'point': point,
                                  'scope': 'reported capacity query; not held allocation or OOM stress'}
                                 for key, value in child['capacity_mib'].items()]
            result['metrics'].append({'field': 'Memory Capacity', 'source': 'child-record.json',
                                      'source_kind': 'pybrml', 'value': child['value'], 'unit': 'MiB',
                                      'point': point, 'repetition': repetition,
                                      'scope': 'reported total capacity; static query'})
        else:
            write_json(directory / 'samples.json', {'samples_ns': child['samples_ns']})
            metric = metric_from_record(child, case, settings['matrix_size'])
            metric['point'] = point
            metric['repetition'] = repetition
            metric['source'] = directory.relative_to(root).as_posix() + '/samples.json'
            result['metrics'] = [metric]
        result.update(status='partial', measurement_status='passed', diagnosis_status='passed')
    except Exception as exc:
        result['error'] = str(exc)
    write_json(directory / 'metrics.json', result)
    return result


def prepare(root, context):
    """Provenance snapshot and static library checks; no device is touched here."""
    paths = {'libsupa-runtime': LIB_SUPA_RUNTIME, 'libsublas': LIB_SUBLAS,
             'sublas.h': SUBLAS_HEADERS}
    for label, candidate in zip(('supa_common_types.h', 'library_types.h'), HEADER_CONSTANTS[1:]):
        paths[label] = candidate
    provenance = {'tools': {}, 'environment': {k: os.environ.get(k, '') for k in ('PATH', 'LD_LIBRARY_PATH')},
                  'backend': 'supa-runtime+sublas ctypes children', 'no_base_workload': True,
                  'runner_source': reference(HERE / 'evidence_runner.py', BASE),
                  'measure_child_source': reference(COMPUTE_CHILD, BASE),
                  'suapi_source': reference(HERE / 'suapi.py', BASE),
                  'contract_source': reference(HERE / 'contract.py', BASE),
                  'runtime_lock': context['runtime_lock'], 'context_sha256': context['context_sha256']}
    missing = sorted(label for label, path in paths.items() if not path.is_file())
    for label, path in sorted(paths.items()):
        provenance['tools'][label] = {'path': str(path), 'present': path.is_file()}
        if path.is_file():
            provenance['tools'][label].update(sha256=sha256(path), bytes=path.stat().st_size,
                                              resolved_path=str(path.resolve()))
    if missing:
        raise FileNotFoundError('vendor toolkit dependencies missing in image: ' + ', '.join(missing))
    if not COMPUTE_CHILD.is_file():
        raise FileNotFoundError('measure_child.py missing next to the runner')
    write_json(root / 'provenance.json', provenance)
    write_json(root / 'toolkit-contract.json', contract_record(context['settings']))
    write_json(root / 'runtime-bindings.json', {'schema_version': 1,
                'method': 'host brsmi UUID+PCI joined to per-point suDeviceGetPCIBusId and '
                          'pybrml driver-order UUID readback',
                'context_sha256': context['context_sha256'], 'devices': context['host']['devices']})
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    raw_context = args.context.read_bytes()
    context = json.loads(raw_context)
    context['context_sha256'] = hashlib.sha256(raw_context).hexdigest()
    ids = [d['host_physical_id'] for d in context['host']['devices']]
    validate_selection(ids)
    settings = validate_settings(context['settings'])
    order = sorted(ids)
    for device in context['host']['devices']:
        device['local_index'] = order.index(device['host_physical_id'])
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'manifest.json').exists():
        raise FileExistsError('result evidence already exists')
    cases = context['cases']
    for case in cases:
        if case not in CASES:
            raise ValueError('unregistered case in context: ' + case)
    manifest = {'schema_version': 1, 'kind': 'toolkit', 'suite': 'biren-brn-toolkit', 'vendor': 'biren',
                'chip': 'BR166', 'run_id': context['run_id'], 'started_at': now(),
                'context_sha256': context['context_sha256'], 'selected_physical_device_ids': ids,
                'settings': settings, 'cases': {}, 'status': 'running',
                'monitoring_status': 'pending-host-finalization', 'diagnosis_status': 'not-run'}
    write_json(root / 'environment.json', {'host': context['host'], 'settings': settings,
                                           'image_identity': context['image_identity']})
    try:
        prepared = prepare(root, context)
        bindings = {d['host_physical_id']: d for d in context['host']['devices']}
    except Exception as exc:
        manifest['setup_error'] = str(exc)
        prepared = None
    for case in cases:
        points = case_points(case, ids, settings['payload_mib'], settings['p2p_bytes'])
        targets = []
        if not points or prepared is None:
            reason = manifest.get('setup_error', 'case resolves to no points')
            directory = root / 'cases' / case / 'unavailable'
            directory.mkdir(parents=True, exist_ok=True)
            (directory / 'unavailable.stderr').write_text(reason + '\n')
            targets.append({'target': 'unavailable', 'commands': [], 'metrics': [],
                            'status': 'failed' if prepared is None else 'resource-blocked',
                            'measurement_status': 'failed' if prepared is None else 'not-run',
                            'monitoring_status': 'not-run', 'diagnosis_status': 'not-run',
                            'error': reason, 'sweep_scope': 'requested case not measured', 'duration_s': 0})
            write_json(directory / 'metrics.json', targets[-1])
        else:
            for point in points:
                for repetition in range(1, settings['repeat'] + 1):
                    targets.append(run_point(root, case, point, repetition, prepared, settings, bindings))
                    print(case, targets[-1]['target'], targets[-1]['measurement_status'], flush=True)
        result = {'targets': targets, 'commands': [cmd for t in targets for cmd in t['commands']],
                  'metrics': [m for t in targets for m in t['metrics']],
                  'duration_s': sum(t['duration_s'] for t in targets),
                  'measurement_status': layer_status(t['measurement_status'] for t in targets),
                  'monitoring_status': 'pending-host-finalization',
                  'diagnosis_status': layer_status(t['diagnosis_status'] for t in targets),
                  'status': 'partial',
                  'sweep_scope': {'physical_ids': ids, 'point_count': len(points), 'repeat': settings['repeat']}}
        if result['measurement_status'] == 'failed':
            result['status'] = 'failed'
        manifest['cases'][case] = result
        write_json(root / 'cases' / case / 'metrics.json', result)
        write_json(root / 'manifest.json', manifest)
    manifest.update(finished_at=now(),
                    measurement_status=layer_status(c['measurement_status'] for c in manifest['cases'].values()),
                    diagnosis_status=layer_status(c['diagnosis_status'] for c in manifest['cases'].values()))
    manifest['status'] = 'failed' if manifest['measurement_status'] == 'failed' else 'partial'
    write_json(root / 'manifest.json', manifest)
    return 1 if manifest['status'] == 'failed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
