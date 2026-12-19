# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Replay one Operation task independently under Kineto and cnperf."""
from pathlib import Path
import shutil
import subprocess
import sys
import time

from runtime.evidence import read, sha, write
from .adapter import IDENTITY_FIELDS, task_digest
from .trace import analyze_events


CNPERF = '/usr/local/neuware/bin/cnperf-cli'
CALLS = 5


def _verify_binding(task, measured):
    observed = measured['vendor_runtime']['framework_observation']
    docker = task['runtime_config']['execution'] == 'docker'
    selected = 0 if docker else task['device_id']
    if (task['worker_device'] != selected or measured['device'] != 'mlu:%d' % selected
            or observed['framework_logical_id'] != selected or not observed.get('uuid')):
        raise ValueError('profile worker differs from measured device')
    if docker and (observed['host_physical_id'] != task['device_id']
                   or observed['uuid'].lower() != task['device_binding']['uuid'].lower()):
        raise ValueError('profile worker differs from host device binding')


def _verify_identity(root, task, measured):
    identity = read(root / 'profile-target-identity.json')
    mismatches = [key for key in IDENTITY_FIELDS if key not in identity or key not in measured
                  or identity[key] != measured[key]]
    if mismatches:
        raise ValueError('profile/measure identity mismatch in ' + ', '.join(mismatches))
    _verify_binding(task, identity)
    if (task_digest(task) != measured['task_sha256'] or task_digest(read(root / 'task.json')) != measured['task_sha256']
            or sha(root / 'inputs.pt') != measured['input_sha256']):
        raise ValueError('profile task or inputs differ from measurement')


def target_window(adapter, root, task, call):
    """The common worker has restored module state and written its identity."""
    request = read(root / 'profile-request.json')
    _verify_identity(root, task, request['identity'])
    if adapter.device.index != task['worker_device']:
        raise ValueError('profile worker selected the wrong MLU ordinal')
    for _ in range(task['case_config']['WARMUP']):
        call()
    adapter.synchronize()
    window = {'calls': CALLS, 'device': adapter.device.index, 'group': request['group']}
    if request['group'] == 'cnperf':
        # cnperf owns this process. Do not start a second profiler inside it.
        for _ in range(CALLS):
            output = call()
            adapter.synchronize()
            del output
        window.update(status='completed', boundary='process capture includes setup and warmup')
    else:
        import torch
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.PrivateUse1],
                                    record_shapes=True) as prof:
            for index in range(CALLS):
                with torch.profiler.record_function('operation_target_%d' % index):
                    output = call()
                    adapter.synchronize()
                    del output
        prof.export_chrome_trace(str(root / 'trace.json'))
        window.update(status='captured', marker='operation_target_',
                      boundary='five synchronized MLU profiler windows')
    write(root / 'profile-window.json', window)


def _replay(root, task, group, timeout):
    folder = (root / 'profiling' / group).resolve()
    entry = {'group': group, 'directory': 'profiling/' + group, 'status': 'partial'}
    if timeout <= 0:
        return {**entry, 'status': 'skipped', 'reason': 'no replay watchdog budget remaining'}
    if group == 'cnperf' and not Path(CNPERF).is_file():
        return {**entry, 'status': 'not-supported', 'reason': 'cnperf-cli unavailable'}
    folder.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, '-B', '-S', str(Path(__file__).resolve().with_name('bootstrap.py')),
               '--root', str(folder), '--phase', 'profile-target']
    if group == 'cnperf':
        data = folder / 'cnperf-data'
        command = [CNPERF, 'record', '-o', str(data), '--', *command]
        entry.update(tool=CNPERF, data_dir='cnperf-data', target=task['case'],
                     boundary='process-wide recording includes setup, warmup and the original target')
    write(folder / 'command.json', {'argv': command})
    try:
        measured = read(root / 'measurement.json')
        if task_digest(task) != measured.get('task_sha256'):
            raise ValueError('profile task differs from the measured task')
        _verify_binding(task, measured)
        identity = {key: measured[key] for key in IDENTITY_FIELDS}
        write(folder / 'profile-request.json', {'group': group, 'identity': identity})
        for name in ('inputs.pt', 'task.json'):
            shutil.copyfile(root / name, folder / name)
        if (task_digest(read(folder / 'task.json')) != measured['task_sha256']
                or sha(folder / 'inputs.pt') != measured['input_sha256']):
            raise ValueError('profile task or inputs differ from measurement')
        with (folder / 'capture.log').open('w') as log:
            proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=str(folder),
                                  timeout=timeout)
        entry['returncode'] = proc.returncode
        if proc.returncode or any((folder / name).exists() for name in
                                  ('bootstrap-error.json', 'profile-target-error.json')):
            raise ValueError('profile replay failed, inspect capture.log and worker errors')
        _verify_identity(folder, task, measured)
        window = read(folder / 'profile-window.json')
        expected = 'completed' if group == 'cnperf' else 'captured'
        if (window.get('status') != expected or window.get('group') != group
                or type(window.get('calls')) is not int or window['calls'] != CALLS
                or type(window.get('device')) is not int or window['device'] != task['worker_device']):
            raise ValueError('incomplete profile window or wrong device')
        entry.update(identity_verified=True, calls=CALLS, device=window['device'])
        if group == 'cnperf':
            files = [p for p in sorted(data.rglob('*')) if p.is_file() and p.stat().st_size]
            if not files:
                raise ValueError('cnperf produced no nonempty recording')
            entry['files'] = {str(p.relative_to(data)): p.stat().st_size for p in files}
            entry['reason'] = 'raw process capture retained, per-kernel counter attribution unavailable'
        else:
            trace = folder / 'trace.json'
            timeline = analyze_events(read(trace).get('traceEvents', []), window['device'], count=CALLS)
            entry.update(status=timeline['status'], reason=timeline.get('reason'),
                         timeline={**timeline, 'trace': trace.name}, trace_sha256=sha(trace))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.TimeoutExpired) as exc:
        entry.update(execution_error=True, reason=str(exc))
    return entry


def collect_counters(root, task, timeout=None):
    return _replay(root, task, 'cnperf', task.get('watchdog_s', 300) - 20 if timeout is None else timeout)


def collect(root, task):
    began = time.monotonic()
    budget = task.get('watchdog_s', 300) - 20
    entry = _replay(root, task, 'timeline', budget)
    result = {'protocol': 'cambricon-mlu-kineto-profile-v1', 'mode': task['profiling_mode'],
              'status': 'measured' if entry.get('status') == 'measured' else 'partial', 'groups': [entry],
              'boundary': 'timeline evidence is diagnostic; it does not qualify performance or prove absence of fallback',
              'counter_groups': [{'group': n, 'status': 'not-supported',
                  'reason': 'no reviewed equivalence to this Ascend group'}
                  for n in ('ArithmeticUtilization','PipeUtilization','Memory','MemoryL0','MemoryUB','ResourceConflictRatio')]}
    if entry.get('execution_error'):
        result['execution_error'] = True
    if task['profiling_mode'] == 'full':
        if entry.get('execution_error'):
            native = {'status': 'skipped', 'reason': 'timeline replay failed, no further device work'}
        else:
            native = collect_counters(root, task, timeout=budget - (time.monotonic() - began))
        result['native_counters'] = native
        result['groups'].append({**native, 'group': 'MLUcnperf'})
        if native.get('execution_error'):
            result['execution_error'] = True
        result['status'] = 'partial'
    result['elapsed_s'] = time.monotonic() - began
    write(root / 'profiling.json', result)
