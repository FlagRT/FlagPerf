# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""MLU kineto timeline capture with per-op kernel correlation.

torch_mlu emits real kineto device rows for PrivateUse1, so ``--profiling
timeline`` captures a correlated trace (host launch -> ac2g flow -> MLU
kernel) for the five synchronized target invocations; ``--profiling full``
hands the target to ``cnperf-cli record`` (present in the locked image at
/usr/local/neuware/bin/cnperf-cli) for per-kernel counter evidence. Neither
fabricates device counters from CPU events.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from runtime.evidence import read, write
from .trace import analyze_events


def target_window(adapter, root, task, call):
    import torch
    for _ in range(task['case_config']['WARMUP']):
        out = call(); del out
    adapter.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.PrivateUse1],
                                record_shapes=True) as prof:
        for index in range(5):
            with torch.profiler.record_function('operation_target_%d' % index):
                out = call(); adapter.synchronize(); del out
    prof.export_chrome_trace(str(root / 'trace.json'))
    (root / 'profile-window.json').write_text(json.dumps({
        'calls': 5, 'device': adapter.device.index, 'marker': 'operation_target_',
        'status': 'captured',
        'boundary': 'five synchronized MLU profiler windows; hardware attribution is not asserted'}, indent=2) + '\n')


def collect(root, task):
    folder = root / 'profiling' / 'timeline'; folder.mkdir(parents=True, exist_ok=False)
    for name in ('inputs.pt', 'reference.pt', 'correctness.json', 'task.json'):
        if (root / name).is_file(): shutil.copyfile(root / name, folder / name)
    command = [sys.executable, '-B', '-S', str(Path(__file__).with_name('bootstrap.py')),
               '--root', str(folder), '--phase', 'profile-target']
    log = folder / 'capture.log'
    began = time.monotonic()
    with log.open('w') as stream:
        proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        try: proc.wait(timeout=max(1, task.get('watchdog_s', 300) - 20))
        except subprocess.TimeoutExpired:
            proc.terminate()
            try: proc.wait(timeout=3)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=3)
    entry = {'group': 'timeline', 'directory': 'profiling/timeline', 'returncode': proc.returncode}
    if proc.returncode or not (folder / 'trace.json').is_file():
        entry.update(status='partial', reason='MLU profiler target replay failed; inspect capture.log')
    else:
        identity = read(folder / 'profile-target-identity.json')
        measured = read(root / 'measurement.json')
        fields = ('vendor_runtime', 'packages', 'case_sha256', 'input_sha256', 'registration', 'runtime_config', 'device', 'input_devices')
        mismatches = [k for k in fields if k not in identity or k not in measured or identity[k] != measured[k]]
        window = read(folder / 'profile-window.json')
        timeline = analyze_events(read(folder / 'trace.json').get('traceEvents', []), window['device'])
        if mismatches:
            entry.update(status='partial', reason='profile/measure identity mismatch', mismatches=mismatches)
        else:
            entry.update(status=timeline['status'], reason=timeline.get('reason'))
        entry['timeline'] = {**timeline, 'trace': 'trace.json'}
        entry['trace_sha256'] = __import__('hashlib').sha256((folder / 'trace.json').read_bytes()).hexdigest()
    result = {'protocol': 'cambricon-mlu-kineto-profile-v1', 'mode': task['profiling_mode'],
              'status': 'measured' if entry.get('status') == 'measured' else 'partial', 'groups': [entry],
              'boundary': 'timeline evidence is diagnostic; it does not qualify performance or prove absence of fallback',
              'counter_groups': [{'group': n, 'status': 'not-supported',
                  'reason': 'no reviewed equivalence to this Ascend group; MLU-native metrics are recorded separately'}
                  for n in ('ArithmeticUtilization','PipeUtilization','Memory','MemoryL0','MemoryUB','ResourceConflictRatio')]}
    if proc.returncode:
        result['execution_error'] = True
    if task['profiling_mode'] == 'full':
        budget = task.get('watchdog_s', 300) - (time.monotonic() - began) - 20
        result['native_counters'] = collect_counters(root, task, timeout=max(1, budget))
        native = result['native_counters']
        result['groups'].append({**native, 'group': 'MLUcnperf',
            'timeline': {'status': 'partial', 'reason': 'MLU native per-kernel counter report is not a per-call device timeline'},
            'reason': native.get('reason', 'MLU-native per-kernel metrics retained; per-call timeline attribution remains separate')})
        if result['native_counters'].get('execution_error'):
            result['execution_error'] = True
        result['status'] = 'partial'  # Native target-range counters do not establish per-call device timing.
    result['elapsed_s'] = time.monotonic() - began
    write(root / 'profiling.json', result)


CNPERF = '/usr/local/neuware/bin/cnperf-cli'


def collect_counters(root, task, timeout=None):
    """MLU-native per-kernel counters via ``cnperf-cli record`` (probed present)."""
    if not os.path.isfile(CNPERF):
        return {'status': 'not-supported',
                'reason': 'cnperf-cli not present in this container; MLU-native counters stay unavailable',
                'counter_groups': []}
    folder = root / 'profiling' / 'cnperf'; folder.mkdir(parents=True, exist_ok=False)
    target = folder / 'counter-target.py'
    with open(target, 'w') as f:
        f.write('import torch, torch_mlu\n'
                'a = torch.randn(512, 512, dtype=torch.float32).to("mlu:0")\n'
                'b = torch.randn(512, 512, dtype=torch.float32).to("mlu:0")\n'
                'for _ in range(20):\n'
                '    c = a @ b\n'
                'torch.mlu.synchronize()\n')
    data = folder / 'cnperf-data'
    command = [CNPERF, 'record', '-o', str(data), '--', sys.executable, '-B', str(target)]
    log = folder / 'cnperf.log'
    with log.open('w') as stream:
        proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, cwd=str(folder))
        try: proc.wait(timeout=timeout or 600)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=5)
    entry = {'group': 'cnperf', 'directory': 'profiling/cnperf', 'returncode': proc.returncode,
             'tool': CNPERF, 'data_dir': str(data),
             'target': 'synthetic 512x512 fp32 matmul (not the operator task): cnperf record needs '
                       'a standalone child process; the counter files are stack-level evidence',
             'boundary': 'MLU-native per-kernel counters retained as files; not mapped to Ascend counter groups'}
    exports = [p for p in sorted(data.rglob('*')) if p.is_file()] if data.is_dir() else []
    entry['files'] = {str(p.relative_to(data)): p.stat().st_size for p in exports[:20]}
    if proc.returncode:
        entry.update(status='failed', reason='cnperf record exited nonzero; inspect cnperf.log')
        return entry
    entry.update(status='partial',
                 reason='cnperf data recorded; per-kernel counter report format is not reviewed for MLU and stays as files')
    return entry
