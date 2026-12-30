"""Performance hooks for the shared bounded device/container lifecycle."""
from argparse import Namespace
import hashlib
import json
import math
from pathlib import Path
import shutil

from benchmarks.case_assets import portable_assets
from benchmarks.computation_contract import contract, validate_config
from benchmarks.day6_contract import CASES as DAY6_CASES, expected_ranks as day6_expected_ranks
from benchmarks.transfer_contract import CASES as TRANSFER_CASES, contract as transfer_contract
from executors.benchmark import parse_benchmark_results, request_assets, snapshot_case_configuration
from executors.common import run_timestamp, write_json
from executors.lifecycle import HostCommands
from executors import preflight
from generate_benchmark_report import generate_benchmark_report


def read(path):
    return json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def validate_metric(metric, correctness, context, context_hash, binding, config):
    case = context.get('case', 'computation-FP32:P800')
    if case in DAY6_CASES:
        from benchmarks.day6_contract import validate_metric as validate_day6_metric
        return validate_day6_metric(metric, correctness, context, context_hash, binding, config, case)
    if case in TRANSFER_CASES:
        from benchmarks.transfer_contract import validate_metric as validate_transfer_metric
        return validate_transfer_metric(metric, correctness, context, context_hash, binding, config)
    spec = contract(case)
    validate_config(config, case)
    for record in (metric, correctness):
        check(record.get('schema_version') == 1 and record.get('status') == 'passed', 'rank artifact failed')
        check(record.get('run_id') == context['run_id'] and record.get('context_sha256') == context_hash,
              'rank artifact context mismatch')
        check(record.get('rank') == 0 and record.get('binding') == binding, 'rank artifact binding mismatch')
    check(metric.get('world_size') == 1 and metric.get('metric') == spec['metric'] and metric.get('unit') == spec['unit'],
          'unexpected rank metric contract')
    check(metric.get('case_assets_sha256') == context['case_assets_sha256'], 'rank case identity mismatch')
    check(metric.get('shape') == [config['M'], config['N'], config['K']] and metric.get('iterations') == config['ITERS']
          and metric.get('warmup') == config['WARMUP'] and metric.get('mode') == config['MODE'], 'rank config drift')
    check(metric.get('implementation') == config['IMPLEMENTATION'], 'rank implementation drift')
    check(correctness.get('seed') == config['SEED'] and correctness.get('dtype') == spec['dtype']
          and correctness.get('reference_dtype') == spec['reference_dtype'], 'correctness config drift')
    checks = [*correctness.get('small_cases', []), correctness.get('shape_before', {}), correctness.get('shape_after', {})]
    check(len(checks) == spec['small_cases'] + 2 and all(record.get('passed') is True and record.get('finite') is True
          and record.get('atol') == config['ATOL'] and record.get('rtol') == config['RTOL'] for record in checks),
          'missing or failed numerical checks')
    if spec['precision'] != 'FP32':
        check(metric.get('output_dtype') == spec['output_dtype'], 'computation output dtype mismatch')
        check(metric.get('dtype') == spec['dtype'] and metric.get('operator') == correctness.get('operator') == spec['operator'],
              'computation dtype/operator mismatch')
        check(metric.get('reference_inputs') == correctness.get('reference_inputs') ==
              spec['reference_inputs'], 'incorrect low-precision reference inputs')
        expected_shapes = spec['shapes']
        check([record.get('shape') for record in correctness['small_cases']] == expected_shapes, 'missing precision diagnostic shapes')
    for name in ('shape_before', 'shape_after'):
        check(correctness[name].get('full_output_finite') is True and correctness[name].get('reduction_size') == config['N'],
              'large shape validation incomplete')
    for key in ('elapsed_seconds', 'value'):
        check(type(metric.get(key)) in (float, int) and math.isfinite(metric[key]) and metric[key] > 0, 'invalid rank ' + key)
    started, finished = metric.get('started_monotonic_ns'), metric.get('finished_monotonic_ns')
    check(type(started) is int and type(finished) is int and finished > started, 'invalid rank clock interval')
    check(math.isclose((finished - started) / 1e9, metric['elapsed_seconds'], rel_tol=1e-12), 'rank elapsed interval differs')
    operations = 2 * config['M'] * config['N'] * config['K'] * config['ITERS']
    check(metric.get('operations') == operations and math.isclose(metric['value'], operations / metric['elapsed_seconds'] / 1e12,
          rel_tol=1e-12), 'rank metric cannot be recomputed')


def rank_artifact_names(output, prefix, ranks):
    """Rank artifact names sorted by numeric rank; two-digit ranks sort after single digits."""
    def order(name):
        try:
            return int(name[len(prefix):-len('.json')])
        except ValueError:
            return -1
    return sorted((path.name for path in output.glob(prefix + '*.json')), key=order)


def validate_stdout(text, raw, case):
    if case in DAY6_CASES:
        from benchmarks.day6_contract import expected_stdout_pairs, parse_stdout_lines
        ranks = raw[0].get('world_size', day6_expected_ranks(case))
        parsed = parse_benchmark_results(text, ranks)
        found = parse_stdout_lines(text)
        per_rank = {}
        for item in found:
            per_rank.setdefault(item['rank'], []).append(item)
        expected_lines = []
        for rank in range(ranks):
            for name, unit, value in expected_stdout_pairs(case, raw[rank]):
                expected_lines.append((rank, name, unit, value))
        check(parsed['status'] == 'passed' and len(found) == len(expected_lines),
              'stdout metric count or rank coverage differs')
        for rank, name, unit, value in expected_lines:
            check(any(candidate['metric'] == name and candidate['unit'] == unit and
                      math.isclose(candidate['value'], value, rel_tol=1e-5)
                      for candidate in per_rank.get(rank, [])),
                  'stdout rank metric differs from durable evidence')
        return
    parsed = parse_benchmark_results(text, 1)
    metrics = parsed['metrics']
    spec = transfer_contract(case) if case in TRANSFER_CASES else contract(case)
    expected = {spec['unit']: raw['value']}
    if case in TRANSFER_CASES:
        expected['GiB/s'] = raw['value_gib_s']
    check(parsed['status'] == 'passed' and len(metrics) == len(expected), 'stdout metric count or status differs')
    check({metric['unit'] for metric in metrics} == set(expected), 'stdout units differ')
    for metric in metrics:
        check(metric['rank'] == 0 and metric['metric'] == spec['metric'] and
              math.isclose(metric['value'], expected[metric['unit']], rel_tol=1e-12),
              'stdout rank metric differs from durable evidence')


class BenchmarkWorkload:
    def __init__(self, request, provider):
        self.request, self.provider = request, provider
        self.assets = request_assets(request)
        self.config = self.assets['merged_config']
        self.ranks = (self.request.nproc_per_node or day6_expected_ranks(self.request.case)) if self.request.case in DAY6_CASES else 1

    def is_capacity_search(self):
        return self.config.get('MODE') == 'capacity' or self.request.case.rpartition(':')[0] == 'main_memory-capacity'

    def monitor_policy(self, enabled):
        policy = dict(self.provider.monitor_policy(enabled))
        if enabled and self.is_capacity_search():
            policy['required_samples_per_target'] = 1
            policy['target_interval_s'] = 0.1
            policy['sampling_scope'] = 'search-type capacity window; >= 1 overlapping sample plus verified post-release recovery'
        return policy

    def initial_summary(self, static):
        cards = f'{self.ranks}-card' if self.request.case in DAY6_CASES else 'single-card'
        implementation = getattr(self.provider, 'benchmark_runtime_label', 'native XPYTORCH')
        scope = f'{cards} {implementation} {self.request.case}; locked runtime; see declared validation scope'
        return {'schema_version': 3, 'kind': 'benchmark', 'case': self.request.case,
                'vendor_display_name': self.provider.display_name, 'static_plan': static,
                'execution_status': 'running', 'measurement_status': 'not_started',
                'qualification': {'mode': self.config['MODE'], 'repetitions_required': 5,
                                  'min_measurement_seconds': 15, 'max_cv_percent': 5,
                                  'expected_ranks': list(range(self.ranks)),
                                  'scope': scope},
                'measurement_evidence_status': 'not_started'}

    def prepare(self, root):
        snapshot_case_configuration(self.request, root / 'control')
        contract = portable_assets(self.assets)
        write_json(root / 'control/case-assets.json', contract)
        write_json(root / 'case-assets.json', contract)
        write_json(root / 'benchmark-result.json', {'schema_version': 1, 'status': 'failed', 'metrics': [],
                                                   'expected_ranks': list(range(self.ranks)), 'observed_ranks': [],
                                                   'missing_ranks': list(range(self.ranks))})

    def context_record(self, root):
        return {'kind': 'benchmark', 'case': self.request.case, 'probe_mode': 'performance',
                'nproc_per_node': self.ranks, 'master_port': self.request.master_port,
                'case_assets_sha256': hashlib.sha256((root / 'control/case-assets.json').read_bytes()).hexdigest()}

    def collect(self, root, context, context_hash, summary):
        output = root / 'artifacts'
        expected_metrics = ['metric-rank-%d.json' % rank for rank in range(self.ranks)]
        expected_correct = ['correctness-rank-%d.json' % rank for rank in range(self.ranks)]
        check(rank_artifact_names(output, 'metric-rank-', self.ranks) == expected_metrics, 'missing/extra rank metrics')
        check(rank_artifact_names(output, 'correctness-rank-', self.ranks) == expected_correct, 'missing/extra correctness ranks')
        metrics = []
        for rank in range(self.ranks):
            metric, correctness = read(output / ('metric-rank-%d.json' % rank)), read(output / ('correctness-rank-%d.json' % rank))
            validate_metric(metric, correctness, context, context_hash, summary['device_bindings'][rank], self.config)
            metrics.append(metric)
        metric = metrics[0]
        summary.update(execution_status='passed', measurement_status='passed', correctness_status='passed',
                       runtime={'image': summary['static_plan']['image'], 'image_id': context['image_identity']['Id'],
                                'lock': summary['static_plan']['runtime_lock']},
                       host_preflight='host-preflight/summary.json', host_postflight='host-postflight/summary.json')
        result = {'schema_version': 1, 'status': 'passed', 'case': self.request.case, 'expected_ranks': list(range(self.ranks)),
                  'observed_ranks': list(range(self.ranks)), 'missing_ranks': [], 'metrics': metrics,
                  'correctness': 'artifacts/correctness-rank-0.json'}
        write_json(root / 'benchmark-result.json', result)
        try:
            events_dir = output / 'benchmark-events'
            check(rank_artifact_names(events_dir, 'measurement-rank-', self.ranks) == ['measurement-rank-%d.json' % rank for rank in range(self.ranks)],
                  'missing/extra measurement events')
            for rank in range(self.ranks):
                event = read(output / 'benchmark-events' / ('measurement-rank-%d.json' % rank))
                check(event.get('kind') == 'measurement-window' and event.get('case') == self.request.case
                      and (event.get('rank'), event.get('local_rank'), event.get('world_size')) == (rank, rank, self.ranks),
                      'measurement event identity mismatch')
                check(event.get('pid') == metrics[rank]['worker_pid'], 'event worker PID mismatch')
                check(event['started_monotonic_ns'] <= metrics[rank]['started_monotonic_ns']
                      < metrics[rank]['finished_monotonic_ns'] <= event['finished_monotonic_ns'],
                      'measurement event does not enclose synchronized timer')
            summary['measurement_evidence_status'] = 'passed'
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            summary.update(status='partial', measurement_evidence_status='partial', measurement_evidence_error=str(exc))
        if self.config['MODE'] == 'qualification' and min(item['elapsed_seconds'] for item in metrics) < 15:
            summary.update(status='partial', qualification_error='measurement window shorter than 15 seconds')

    def monitor_windows(self, root, monitor, summary):
        windows = []
        if summary.get('measurement_evidence_status') != 'passed':
            return []
        for rank in range(self.ranks):
            path = root / ('artifacts/metric-rank-%d.json' % rank)
            if not path.is_file():
                return []
            metric = read(path)
            windows.append({'role': 'measurement', 'rank': rank, 'device_id': metric['binding']['resource_key'],
                            'started_monotonic_ns': metric['started_monotonic_ns'], 'finished_monotonic_ns': metric['finished_monotonic_ns'],
                            'started_offset_s': metric['started_monotonic_ns'] / 1e9 - monitor.origin_monotonic_s,
                            'finished_offset_s': metric['finished_monotonic_ns'] / 1e9 - monitor.origin_monotonic_s})
        return windows

    def finalize(self, root, summary):
        try:
            context_path = root / 'control/host-context.json'
            if context_path.is_file():
                host = read(context_path)['host']
                shared = bool(host.get('foreign_occupancy_observed'))
                degraded = any(any(d.get('uncorrectable_ecc_counts', [])) for d in host['devices'])
                summary['resource_scope'] = 'shared' if shared else 'selected-card-idle-at-preflight'
                summary['health_status'] = 'degraded' if degraded else 'observed-clean' if all(
                    d.get('health_status') == 'observed-clean' for d in host['devices']) else 'unknown'
                summary['performance_qualification'] = 'not-qualified' if shared or degraded else 'requires-five-run-audit'
            logs = read(root / 'container-logs.json') if (root / 'container-logs.json').is_file() else {}
            text = logs.get('stdout', '') + logs.get('stderr', '')
            (root / 'runner.log').write_text(text)
            if summary.get('measurement_status') == 'passed':
                metrics = read(root / 'benchmark-result.json')['metrics']
                raw = metrics if self.request.case in DAY6_CASES else metrics[0]
                check(logs.get('returncode') == 0, 'container log retrieval failed')
                validate_stdout(text, raw, self.request.case)
            monitor = {}
            if self.request.monitor == 'off':
                write_json(root / 'benchmark-monitor/summary.json', {'schema_version': 2, 'vendor': self.provider.name,
                           'status': 'not-run', 'policy': self.monitor_policy(False), 'workload_windows': []})
            else:
                path = root / 'benchmark-monitor/summary.json'
                if path.is_file():
                    monitor = read(path)
                    monitor['policy'] = self.monitor_policy(True)
                    write_json(path, monitor)
            gate = getattr(self.provider, 'qualification_blocker', None)
            if gate and context_path.is_file():
                reason = gate(summary, host, monitor)
                if reason:
                    summary.update(performance_qualification='not-qualified', qualification_reason=reason)
                if monitor.get('health_status') == 'degraded' or monitor.get('health_faults'):
                    summary.update(health_status='degraded', status='failed')
                    summary.setdefault('failure_stage', 'measurement-health')
                elif monitor.get('health_status') != 'observed-clean' and summary.get('health_status') != 'degraded':
                    summary['health_status'] = 'unknown'
            probe = root / 'artifacts/probe.json'
            if probe.is_file():
                shutil.copyfile(probe, root / 'container-preflight.json')
        except Exception as exc:
            summary.update(status='failed', measurement_status='failed', finalization_error=str(exc))
        if summary['status'] == 'failed':
            summary['execution_status'] = 'failed'
            if summary.get('measurement_status') != 'passed':
                summary['measurement_status'] = 'failed'
        if self.config['MODE'] == 'qualification' and self.request.monitor != 'on' and summary['status'] == 'passed':
            summary.update(status='partial', qualification_error='qualification requires measurement telemetry')

    def render_report(self, root):
        return generate_benchmark_report(root)


def execute(request, static, config, provider):
    HostCommands(request.privilege_command)
    root = request.result_dir or request.context.resolved_result_root(config) / ('benchmark-' + run_timestamp())
    args = Namespace(dry_run=False, allow_candidate_runtime=request.allow_candidate_runtime,
                     timeout=request.context.timeout, reservation_end=request.reservation_end,
                     reservation_reference=request.reservation_reference, result_dir=root,
                     privilege_command=request.privilege_command, monitor=request.monitor, probe_mode='performance')
    return preflight.execute(args, prepared=(static, config, provider), workload=BenchmarkWorkload(request, provider))
