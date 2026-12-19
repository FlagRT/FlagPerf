# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Selected-identity Cambricon telemetry from one cnmon info query per round."""
import hashlib
import json
import threading
import time

from executors.lifecycle import HostCommands, save

from base.vendors.cambricon.cnmon import CNMON, parse_info
from base.vendors.cambricon.preflight import card_info_arguments, validate_health


class UsageMonitor:
    def __init__(self, targets, *, commands=None, interval_s=1.0):
        if not targets or len({t['device_id'] for t in targets}) != len(targets) or interval_s <= 0:
            raise ValueError('explicit unique monitor targets and positive interval required')
        self.targets = list(targets)
        self.commands = commands or HostCommands()
        self.query_arguments = card_info_arguments
        self.interval_s = interval_s
        self.origin_monotonic_s = time.monotonic()
        self.raw_records, self.samples = [], []
        self.stop_event = threading.Event()
        self.thread = None

    def collect_once(self):
        # All targets in a round share one cnmon snapshot.
        query = self.commands.run([CNMON, 'info'], timeout=10)
        self.raw_records.append(query)
        started_offset_s = query['started_monotonic_s'] - self.origin_monotonic_s
        finished_offset_s = query['finished_monotonic_s'] - self.origin_monotonic_s
        cards = {}
        if not query['returncode']:
            try:
                cards = {row['host_physical_id']: row for row in parse_info(query['stdout'])}
            except ValueError:
                cards = {}
        for target in self.targets:
            sample = {'device_id': target['device_id'], 'physical_id': target['physical_id'],
                      'started_offset_s': started_offset_s, 'finished_offset_s': finished_offset_s,
                      'values': {}, 'valid': False}
            try:
                if query['returncode']:
                    raise ValueError('telemetry command failed or timed out')
                card = cards[target['physical_id']]
                from base.vendors.cambricon.provider import validate_uuid
                # cnmon info carries the UUID but no Bus-Id column (pci_bdf is
                # joined from the cnmon table at preflight); compare pci only
                # when the monitor row actually carries it.
                if (validate_uuid(card['uuid']) != validate_uuid(target['uuid']) or
                        (target.get('pci_bdf') and card.get('pci_bdf')
                         and card['pci_bdf'] != target['pci_bdf'].lower())):
                    raise ValueError('telemetry identity changed')
                sample['health'] = {key: card.get(key) for key in ('health_device', 'health_driver')}
                try:
                    validate_health(card)
                except RuntimeError:
                    sample['health_fault'] = True
                    raise
                # N/A fields stay absent (never zero): the report marks them
                # unavailable instead of drawing a fake idle point.
                sample.update(values={k: v for k, v in card.items() if v is not None and k in (
                    'utilization_percent', 'used_memory_mib', 'total_memory_mib',
                    'temperature_chip_c', 'power_w')})
                # Both metrics in the provider's monitor policy must be observed
                # before a sample counts as valid (missing utilization never
                # counts as a valid idle point — reviewer fix mirrored).
                missing = [key for key in ('utilization_percent', 'used_memory_mib')
                           if key not in sample['values']]
                if missing:
                    raise ValueError('required telemetry unavailable: ' + ', '.join(missing))
                sample['valid'] = True
                if card.get('telemetry_unavailable'):
                    sample['telemetry_unavailable'] = list(card['telemetry_unavailable'])
            except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                sample['error'] = str(exc)
            self.samples.append(sample)

    def _loop(self):
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                self.collect_once()
            except Exception as exc:
                self.raw_records.append({'error': str(exc), 'returncode': 127})
                for target in self.targets:
                    self.samples.append({'device_id': target['device_id'], 'valid': False, 'values': {},
                                         'started_offset_s': started - self.origin_monotonic_s,
                                         'finished_offset_s': time.monotonic() - self.origin_monotonic_s,
                                         'error': str(exc)})
            self.stop_event.wait(max(0, self.interval_s - (time.monotonic() - started)))

    def start(self):
        if self.thread is not None:
            raise RuntimeError('monitor already started')
        self.thread = threading.Thread(target=self._loop, name='flagperf-cambricon-sampler', daemon=False)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(int(5 + self.interval_s) + 2)
            if self.thread.is_alive():
                raise RuntimeError('sampler did not stop within bounded command budget')

    def finish(self, root, directory, windows, extensions, *, min_samples_per_target=10,
               primary_role='measurement', window_semantics='', target_resource=None):
        self.stop()
        directory.mkdir(parents=True, exist_ok=True)
        refs = {}
        for name, rows in [('samples.raw.jsonl', self.raw_records), ('samples.jsonl', self.samples)]:
            path = directory / name
            path.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows))
            refs[name] = {'path': str(path.relative_to(root)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                          'bytes': path.stat().st_size}
        counts = {t['device_id']: 0 for t in self.targets}
        invalid = 0
        faults = []
        for sample in self.samples:
            matching = [w for w in windows if w.get('role') == primary_role and w.get('device_id') == sample['device_id']
                        and w['finished_offset_s'] > w['started_offset_s']
                        and sample['started_offset_s'] <= w['finished_offset_s']
                        and sample['finished_offset_s'] >= w['started_offset_s']]
            if matching:
                if sample['valid']:
                    counts[sample['device_id']] += 1
                else:
                    invalid += 1
                    if sample.get('health_fault'):
                        faults.append({'device_id': sample['device_id'], 'health': sample['health'],
                                       'started_offset_s': sample['started_offset_s'], 'error': sample['error']})
        reasons = [f'{key}: {count}/{min_samples_per_target} valid samples' for key, count in counts.items()
                   if count < min_samples_per_target]
        if invalid:
            reasons.append(f'{invalid} invalid samples in observation window')
        result = {'schema_version': 2, 'vendor': 'cambricon', 'collector': 'cnmon info text per round',
                  'status': 'partial' if reasons else 'passed', 'reasons': reasons, 'targets': self.targets,
                  'health_faults': faults,
                  'health_status': 'degraded' if faults else 'unknown' if reasons else 'observed-clean',
                  'clock_domain': 'same-host Linux monotonic', 'workload_windows': list(windows),
                  'window_semantics': window_semantics, 'target_resource': target_resource,
                  'primary_sample_counts_by_target': counts, 'sample_counts_by_target': counts,
                  'raw_samples': refs['samples.raw.jsonl'], 'parsed_samples': refs['samples.jsonl'],
                  'extensions': list(extensions), 'total_sample_commands': len(self.raw_records)}
        save(directory / 'summary.json', result)
        return result
