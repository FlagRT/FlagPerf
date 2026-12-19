# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""CPU-only cambricon vendor, monitor and gate contracts (review-fix guards).

Covers the surfaces the 2026-12-17 review found defect-prone: cnmon parsing
(range gates, N/A units, conditional serial), the three-sample occupancy gate
(review M3: every sample must carry complete telemetry), provider/probe timeout
gates (review M5: one shared 30..600 bound), uuid-only identity, and the trace
correlation analyzer used by Operation.
"""
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from base.vendors.protocol import ConfigurationError
from base.vendors.cambricon import cnmon as cnmon_mod
from base.vendors.cambricon.cnmon import _clean, _integer, _number, machine_inventory, parse_info
from base.vendors.cambricon.provider import PERFORMANCE_CASES, validate_uuid
from base.vendors.cambricon import container_probe, preflight
from base.vendors.registry import PROVIDERS, get_provider

UUID0 = '40003027-1111-2222-3333-444455556666'
UUID1 = '40003027-aaaa-bbbb-cccc-ddddeeeeffff'


def cnmon_dump(uuids=(UUID0, UUID1), used=(0, 0), util=(0, 0), serials=('', 'SN-B'), driver='v6.5.52'):
    blocks = []
    for index, uuid in enumerate(uuids):
        serial = '\n        SN                          : %s' % serials[index] if serials[index] else ''
        blocks.append(
            'Card %d\n'
            '        Product Name                : MLU590-M9\n'
            '        UUID                        : %s%s\n'
            '        Firmware                    : 1.10.1\n'
            '        Driver                      : %s\n'
            '        Compute Mode                : Default\n'
            '    Health State\n'
            '            Device                  : Good\n'
            '            Driver                  : Running\n'
            '    Physical Memory Usage\n'
            '            Total                   : 98304 MiB\n'
            '            Used                    : %d MiB\n'
            '    Utilization\n'
            '            MLU Average             : %d %%\n'
            '    Power\n'
            '            Usage                   : 95.5 W\n'
            '    Temperature\n'
            '            Chip                    : 40 C\n'
            % (index, uuid, serial, driver, used[index], util[index]))
    return '\n'.join(blocks) + '\n'


def na_variant(text):
    """A dump whose utilization and memory telemetry went N/A (lost mid-run)."""
    return (text.replace('            MLU Average             : 0 %', '            MLU Average             : N/A')
                .replace('            Used                    : 0 MiB', '            Used                    : N/A')
                .replace('            Total                   : 98304 MiB', '            Total                   : N/A'))


def two_row_inventory(serials=('', 'SN-B')):
    rows = parse_info(cnmon_dump(serials=serials))
    for row, bdf in zip(rows, ('0000:00:00.0', '0000:00:01.0')):
        row['pci_bdf'] = bdf
    return rows


def bus_join(rows):
    return {row['host_physical_id']: row['pci_bdf'] for row in rows}


class CnmonParseTests(unittest.TestCase):
    def test_parse_info_returns_ordered_records_with_identity(self):
        rows = parse_info(cnmon_dump())
        self.assertEqual([r['host_physical_id'] for r in rows], [0, 1])
        self.assertEqual([r['uuid'] for r in rows], [UUID0, UUID1.upper()])
        self.assertEqual([r['name'] for r in rows], ['MLU590-M9', 'MLU590-M9'])
        self.assertEqual([r.get('serial') for r in rows], [None, 'SN-B'])

    def test_canonical_uuid_is_uppercase(self):
        rows = parse_info(cnmon_dump(uuids=(UUID0.lower(),)))
        self.assertEqual(rows[0]['uuid'], UUID0)

    def test_missing_field_is_absent_never_zero(self):
        text = cnmon_dump(uuids=(UUID0,)).replace('            Usage                   : 95.5 W\n', '')
        rows = parse_info(text)
        self.assertNotIn('power_w', rows[0])

    def test_na_telemetry_maps_to_none_and_is_recorded(self):
        rows = parse_info(na_variant(cnmon_dump(uuids=(UUID0,))))
        self.assertIsNone(rows[0].get('utilization_percent'))
        self.assertIsNone(rows[0].get('used_memory_mib'))
        self.assertIn('utilization_percent', rows[0]['telemetry_unavailable'])
        self.assertIn('used_memory_mib', rows[0]['telemetry_unavailable'])

    def test_na_with_unit_suffix_is_missing_not_invalid(self):
        self.assertIsNone(_clean('N/A W'))
        self.assertIsNone(_clean('N/A MiB'))
        self.assertIsNone(_number(_clean('N/A C'), 'temperature'))
        self.assertEqual(_number('95.5 W', 'power'), 95.5)
        self.assertEqual(_number(_clean('40 C'), 'temperature'), 40.0)
        self.assertEqual(_integer(_clean('98304 MiB'), 'memory'), 98304)
        self.assertIsNone(_integer(_clean('N/A MiB'), 'memory'))

    def test_out_of_range_utilization_is_rejected(self):
        bad = cnmon_dump().replace('MLU Average             : 0 %', 'MLU Average             : 150 %', 1)
        with self.assertRaises(ValueError):
            parse_info(bad)

    def test_memory_used_above_total_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_info(cnmon_dump(used=(98305, 0)))

    def test_duplicate_uuid_is_rejected(self):
        rows = two_row_inventory()
        rows[1]['uuid'] = rows[0]['uuid']
        with patch.object(cnmon_mod, 'parse_bus_id_all', return_value=bus_join(rows)), \
                patch.object(cnmon_mod, 'parse_info', return_value=rows):
            with self.assertRaises(ValueError):
                machine_inventory('', '', [0, 1])

    def test_absent_serial_column_does_not_fake_duplicates(self):
        rows = two_row_inventory(serials=('', ''))
        self.assertEqual(len(rows), 2)
        with patch.object(cnmon_mod, 'parse_bus_id_all', return_value=bus_join(rows)), \
                patch.object(cnmon_mod, 'parse_info', return_value=rows):
            machine_inventory('', '', [0, 1])  # must not raise

    def test_present_serial_duplicates_are_rejected(self):
        rows = two_row_inventory(serials=('SN-A', 'SN-A'))
        with patch.object(cnmon_mod, 'parse_bus_id_all', return_value=bus_join(rows)), \
                patch.object(cnmon_mod, 'parse_info', return_value=rows):
            with self.assertRaises(ValueError):
                machine_inventory('', '', [0, 1])

    def test_missing_uuid_identity_is_rejected(self):
        rows = two_row_inventory()
        rows[1]['uuid'] = None
        with patch.object(cnmon_mod, 'parse_bus_id_all', return_value=bus_join(rows)), \
                patch.object(cnmon_mod, 'parse_info', return_value=rows):
            with self.assertRaises(ValueError):
                machine_inventory('', '', [0, 1])


class OccupancyGateTests(unittest.TestCase):
    """The three-sample gate: complete telemetry in EVERY sample (review M3)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_inspect(self, dumps, allow_shared=False, inventory=None):
        commands = Mock()
        per_card = list(dumps)

        def checked(args, timeout=None, evidence=None):
            if evidence is not None and evidence.name == 'machine-info.json':
                return {'arguments': args, 'stdout': inventory or dumps[0], 'stderr': '', 'returncode': 0}
            if evidence is not None and evidence.name == 'machine-table.json':
                return {'arguments': args, 'stdout': '', 'stderr': '', 'returncode': 0}
            text = per_card.pop(0) if per_card else dumps[-1]
            return {'arguments': args, 'stdout': text, 'stderr': '', 'returncode': 0}

        commands.checked.side_effect = checked
        commands.run.return_value = {'arguments': [], 'stdout': '', 'stderr': '', 'returncode': 0,
                                     'started_monotonic_s': 0.0, 'finished_monotonic_s': 1.0}
        with patch.object(cnmon_mod, 'parse_bus_id_all',
                          side_effect=lambda raw, ids: {i: '0000:00:0%d.0' % i for i in ids}), \
                patch.object(preflight, 'check_nodes'), \
                patch.object(preflight, 'inspect_handles', return_value=[]), \
                patch('base.vendors.cambricon.runtime.locked_host_observation',
                      return_value={'driver': 'v6.5.52'}):
            return preflight.inspect_host({'expected_device_ids': [0], 'allow_readonly_smi_handles': False},
                                          [0], commands, self.directory / 'pf', allow_shared=allow_shared)

    def test_three_idle_samples_pass(self):
        result = self.run_inspect([cnmon_dump(uuids=(UUID0,))] * 3)
        self.assertEqual(result['status'], 'passed')
        self.assertFalse(result['foreign_occupancy_observed'])

    def test_busy_sample_in_any_position_fails_closed(self):
        dumps = [cnmon_dump(uuids=(UUID0,)),
                 cnmon_dump(uuids=(UUID0,), used=(50000, 0)),
                 cnmon_dump(uuids=(UUID0,))]
        with self.assertRaises(RuntimeError):
            self.run_inspect(dumps)

    def test_na_telemetry_in_later_samples_fails_closed(self):
        # review M3 regression: [fine, N/A, N/A] used to pass as idle because
        # only samples[0] was gated and None counted as unoccupied.
        fine = cnmon_dump(uuids=(UUID0,))
        with self.assertRaises(RuntimeError):
            self.run_inspect([fine, na_variant(fine), na_variant(fine)])

    def test_na_telemetry_in_first_sample_fails_closed(self):
        fine = cnmon_dump(uuids=(UUID0,))
        with self.assertRaises(RuntimeError):
            self.run_inspect([na_variant(fine), fine, fine])

    def test_last_sample_device_fault_blocks_shared_run(self):
        good = cnmon_dump(uuids=(UUID0,))
        with self.assertRaisesRegex(RuntimeError, 'health state'):
            self.run_inspect([good, good, good.replace('Good', 'Bad')], allow_shared=True)

    def test_driver_fault_in_a_later_sample_blocks_exclusive_run(self):
        good = cnmon_dump(uuids=(UUID0,))
        with self.assertRaisesRegex(RuntimeError, 'driver health'):
            self.run_inspect([good, good.replace('Running', 'Stopped'), good])

    def test_bad_inventory_health_is_not_hidden_by_clean_samples(self):
        good = cnmon_dump(uuids=(UUID0,))
        with self.assertRaisesRegex(RuntimeError, 'health state'):
            self.run_inspect([good] * 3, inventory=good.replace('Good', 'N/A'))

    def test_identity_drift_between_samples_fails(self):
        dumps = [cnmon_dump(uuids=(UUID0,)), cnmon_dump(uuids=(UUID1,)), cnmon_dump(uuids=(UUID0,))]
        with self.assertRaises(RuntimeError):
            self.run_inspect(dumps)

    def test_shared_occupancy_is_recorded_not_hidden(self):
        result = self.run_inspect([cnmon_dump(uuids=(UUID0,), used=(50000, 0))] * 3, allow_shared=True)
        self.assertEqual(result['status'], 'passed')
        self.assertTrue(result['foreign_occupancy_observed'])


class MeasurementHealthTests(unittest.TestCase):
    def test_single_fault_in_window_cannot_be_diluted_by_ten_clean_samples(self):
        from base.monitoring.cambricon_usage import UsageMonitor
        good = cnmon_dump(uuids=(UUID0,))
        for fault in (good.replace('Good', 'Bad'), good.replace('Running', 'Stopped'),
                      good.replace('Good', 'N/A'), good):
            with tempfile.TemporaryDirectory() as directory, self.subTest(output=fault):
                target = dict(device_id='cambricon/' + UUID0, physical_id=0, uuid=UUID0)
                monitor = UsageMonitor([target], commands=Mock())
                for i in range(11):
                    start = monitor.origin_monotonic_s + i
                    monitor.commands.run.return_value = dict(returncode=0, stdout=fault if i == 4 else good,
                        started_monotonic_s=start, finished_monotonic_s=start+0.1)
                    monitor.collect_once()
                root = Path(directory)
                summary = monitor.finish(root, root / 'monitor', [dict(role='measurement',
                    device_id=target['device_id'], started_offset_s=0, finished_offset_s=11)], [])
                self.assertEqual(summary['status'], 'passed' if fault == good else 'partial')
                self.assertEqual(summary['health_status'], 'observed-clean' if fault == good else 'degraded')
                self.assertEqual(len(summary['health_faults']), int(fault != good))
                self.assertEqual(summary['primary_sample_counts_by_target'][target['device_id']],
                                 11 if fault == good else 10)

    def test_five_stable_runs_preserve_runtime_and_health_limits(self):
        import hashlib
        from qualification import summarize

        # Isolate the qualification policy from the individual rank formula checks.
        with tempfile.TemporaryDirectory() as directory, patch('executors.bounded_benchmark.validate_metric'):
            roots = []
            for i in range(5):
                root = Path(directory) / str(i)
                roots.append(root)
                binding = {'resource_key': 'cambricon/' + UUID0}
                metric = dict(rank=0, binding=binding, mode='qualification', elapsed_seconds=16,
                              metric='throughput', unit='TFLOPS', value=20, case_assets_sha256='fixed')
                summary = dict.fromkeys(('status', 'execution_status', 'measurement_status', 'correctness_status',
                    'measurement_evidence_status', 'monitoring_status', 'postflight_status', 'cleanup_status'), 'passed')
                summary.update(run_id=str(i), lease_released=True, qualification={'mode': 'qualification'},
                               runtime={'image_id': 'fixed'}, device_bindings=[binding],
                               static_plan=dict(runtime_lock=dict(image_manifest=dict(validated=False, release_stage='candidate'))))
                assets = dict(merged_config={})
                documents = {
                    'summary.json': summary, 'control/case-assets.json': assets,
                    'control/host-context.json': dict(vendor='cambricon', host=dict(devices=[{}]),
                        case_assets_sha256=hashlib.sha256(json.dumps(assets).encode()).hexdigest()),
                    'benchmark-result.json': dict(status='passed', metrics=[metric], expected_ranks=[0],
                                                  observed_ranks=[0], missing_ranks=[]),
                    'benchmark-monitor/summary.json': dict(status='passed', health_status='observed-clean',
                        primary_sample_counts_by_target={binding['resource_key']: 10}),
                    'artifacts/metric-rank-0.json': metric, 'artifacts/correctness-rank-0.json': {},
                    'code-identity.json': dict(source_sha256={'driver': 'fixed'})}
                for name, record in documents.items():
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(record))
            for health in ('observed-clean', 'unknown', 'degraded'):
                monitor = roots[0] / 'benchmark-monitor/summary.json'
                monitor.write_text(json.dumps(dict(json.loads(monitor.read_text()), health_status=health)))
                result = summarize(roots)
                self.assertEqual(result['health_status'], health)
                self.assertEqual(result['qualification_status'], 'not-qualified')
                self.assertEqual(result['stability_status'], 'passed')

    def test_candidate_runtime_and_missing_health_never_qualify(self):
        gate = get_provider('cambricon').qualification_blocker
        manifest = dict(validated=False, release_stage='candidate')
        summary = dict(static_plan=dict(runtime_lock=dict(image_manifest=manifest)))
        monitor = dict(health_status='observed-clean')
        self.assertIn('candidate', gate(summary, {}, monitor))
        manifest.update(validated=True, release_stage='validated')
        self.assertIsNone(gate(summary, {}, monitor))
        self.assertTrue(gate(summary, {}, {}))
        self.assertTrue(gate(summary, {}, dict(health_status='degraded')))
        self.assertTrue(gate(summary, dict(foreign_handles_authorized=True), monitor))


def benchmark_context(timeout):
    return {'schema_version': 1, 'kind': 'benchmark', 'vendor': 'cambricon', 'probe_mode': 'performance',
            'allow_candidate_runtime': True, 'run_id': 'r1', 'timeout': timeout}


class TimeoutGateTests(unittest.TestCase):
    """One shared 30..600 benchmark bound across provider and container probe (review M5)."""

    def test_probe_rejects_above_600(self):
        with self.assertRaises(RuntimeError):
            container_probe.validate_context(benchmark_context(601), {}, [])

    def test_probe_rejects_below_30(self):
        with self.assertRaises(RuntimeError):
            container_probe.validate_context(benchmark_context(29), {}, [])

    def test_probe_allows_600_through_the_timeout_gate(self):
        # 600 crosses the timeout gate and fails later (no reservation yet) --
        # proving the bound is 600, not something smaller.
        with self.assertRaises(RuntimeError) as caught:
            container_probe.validate_context(benchmark_context(600), {}, [])
        self.assertNotIn('invalid probe timeout', str(caught.exception))

    def test_provider_rejects_above_600(self):
        provider = get_provider('cambricon')
        request = Mock()
        request.case = 'computation-FP32:MLU590'
        request.context.timeout = 601
        request.context.result_root = None
        request.result_dir = None
        request.allow_privileged_root = False
        with patch('base.benchmarks.computation_contract.validate_config'), \
                self.assertRaises(ConfigurationError):
            provider.validate_benchmark(request, {})

    def test_provider_accepts_600(self):
        provider = get_provider('cambricon')
        request = Mock()
        request.case = 'computation-FP32:MLU590'
        request.context.timeout = 600
        request.context.selection_request.return_value = {"requested_ids": [5]}
        request.nproc_per_node = None
        request.context.result_root = None
        request.result_dir = None
        request.allow_privileged_root = False
        with patch('base.benchmarks.computation_contract.validate_config'):
            provider.validate_benchmark(request, {})  # must not raise

    def test_performance_cases_do_not_include_a_long_p2p_window(self):
        for case in PERFORMANCE_CASES:
            self.assertTrue(case.startswith(('computation-', 'interconnect-')), case)


class IdentityAndContractTests(unittest.TestCase):
    def test_uuid_validation(self):
        for good in (UUID0, UUID0.lower()):
            validate_uuid(good)
        for bad in ('', 'n/a', '   ', None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_uuid(bad)
        # digits are normalized (identity normalization, not a format check)
        self.assertEqual(validate_uuid(12345), '12345')

    def test_registry_has_cambricon_vendor_and_telemetry(self):
        self.assertIn('cambricon', PROVIDERS)

    def test_provider_rejects_unregistered_case(self):
        provider = get_provider('cambricon')
        request = Mock()
        request.case = 'computation-FP64:MLU590'
        with self.assertRaises(ConfigurationError):
            provider.validate_benchmark(request, {})

    def test_probe_requires_candidate_authorization_for_candidate_manifest(self):
        context = benchmark_context(600)
        context['allow_candidate_runtime'] = False
        with self.assertRaises(RuntimeError) as caught:
            container_probe.validate_context(context, {}, [])
        self.assertIn('candidate runtime', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
