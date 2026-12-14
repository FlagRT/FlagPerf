"""CPU-only biren vendor, monitor and driver-routing contracts (pre-registration)."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from base.vendors.protocol import ConfigurationError
from base.vendors.biren.provider import (
    PERFORMANCE_CASES, BirenProvider, binding_records, card_node, validate_pci_bdf, validate_uuid,
)
from base.vendors.registry import PROVIDERS, get_provider
from monitoring.biren_usage import UsageMonitor

U0 = 'AP0H4308011'
U1 = 'RX000312074'
CSV = ('1, Biren166M, AP0H4308011, , 00000000:05:00.0, 1.12.0, 65024, 64, 0, 40, 118, 550, 1100, 1800\n'
       '2, Biren166M, RX000312074, , 00000000:63:00.0, 1.12.0, 65024, 640, 3, 34, 119, 550, 1100, 1800\n')


class FakeCommands:
    def __init__(self, stdout):
        self.stdout = stdout
        self.calls = []
        self.origin = time.monotonic()

    def run(self, arguments, timeout=None, **kwargs):
        self.calls.append(list(arguments))
        return {'arguments': list(arguments), 'stdout': self.stdout, 'stderr': '', 'returncode': 0,
                'started_monotonic_s': self.origin, 'finished_monotonic_s': self.origin + 1.0}


def device_record(slot, uuid_text, bdf):
    return {'host_physical_id': slot, 'pci_bdf': validate_pci_bdf(bdf), 'uuid': uuid_text,
            'host_device_node': card_node(slot), 'container_node': card_node(slot),
            'device_minor': slot}


def targets_pair():
    return [{'device_id': 'biren/' + U0, 'physical_id': 1, 'pci_bdf': '00000000:05:00.0', 'uuid': U0},
            {'device_id': 'biren/' + U1, 'physical_id': 2, 'pci_bdf': '00000000:63:00.0', 'uuid': U1}]


def computation_config(precision, implementation):
    tolerance = 1e-4 if precision == 'FP32' else 0.008
    return dict(M=32, N=32, K=32, WARMUP=1, ITERS=10, SEED=0, MODE='smoke',
                ATOL=tolerance, RTOL=tolerance, DIST_BACKEND='gloo', OPERATOR='torch.mm',
                DTYPE='float32' if precision == 'FP32' else 'bfloat16', IMPLEMENTATION=implementation)


class NativeStackTests(unittest.TestCase):
    def test_case_selects_the_only_valid_implementation(self):
        from base.benchmarks.computation_contract import validate_config
        for chip in ('P800', 'PPU', 'BR166'):
            correct, wrong = ('native-supa', 'native-xpytorch') if chip == 'BR166' else (
                'native-xpytorch', 'native-supa')
            for precision in ('FP32', 'BF16'):
                case = f'computation-{precision}:{chip}'
                with self.subTest(case=case):
                    validate_config(computation_config(precision, correct), case)
                    with self.assertRaises(ConfigurationError):
                        validate_config(computation_config(precision, wrong), case)


    def test_copy_memory_and_collective_contracts_are_chip_scoped(self):
        from base.benchmarks import day6_contract, transfer_contract
        for chip, backend in (('P800', 'cpu:gloo,cuda:flagcx'), ('PPU', 'cpu:gloo,cuda:nccl'),
                              ('BR166', 'cpu:gloo,supa:sccl')):
            impl = 'native-supa' if chip == 'BR166' else 'native-xpytorch'
            wrong = 'native-xpytorch' if chip == 'BR166' else 'native-supa'
            config = dict(Melements=1, WARMUP=1, ITERS=10, DTYPE='float32', IMPLEMENTATION=impl)
            for family in ('interconnect-MPI_intraserver', 'interconnect-P2P_intraserver', 'main_memory-bandwidth'):
                case = family + ':' + chip
                valid = dict(config, DIST_BACKEND='gloo' if family.startswith('main_') else backend)
                day6_contract.validate_config(valid, case)
                for bad in (dict(valid, IMPLEMENTATION=wrong), dict(valid, DIST_BACKEND='invalid')):
                    with self.subTest(case=case, bad=bad), self.assertRaises(ConfigurationError):
                        day6_contract.validate_config(bad, case)
            copy = dict(config, PAYLOAD_BYTES=4096, SEED=1, DIRECTION='h2d', MODE='smoke',
                        PIN_MEMORY=False, NON_BLOCKING=False, REUSE_DESTINATION=True, DIST_BACKEND='gloo')
            if chip != 'BR166':
                transfer_contract.validate_config(copy, 'interconnect-h2d:' + chip)
            with self.assertRaises(ConfigurationError):
                transfer_contract.validate_config(dict(copy, IMPLEMENTATION='native-supa'), 'interconnect-h2d:' + chip)
        with self.assertRaises(ConfigurationError):
            day6_contract.communication_backend('unknown')


class HostGateTests(unittest.TestCase):
    busy = CSV.splitlines()[1]
    idle = busy.replace(', 3, 34,', ', 0, 34,')
    handles = {'returncode': 0, 'stdout': ' 321 457', 'stderr': '/dev/biren/card_2:'}

    def inspect(self, machine, card, *, allow='1', toolkit=False, handles=None):
        from base.vendors.biren import preflight
        commands = Mock()
        commands.checked.side_effect = [{'stdout': machine}, {'stdout': card}]
        commands.run.return_value = self.handles if handles is None else handles
        function = preflight.inspect_host
        if toolkit:
            from executors.biren_toolkit import inspect
            function = inspect
        with tempfile.TemporaryDirectory() as tmp, patch.object(preflight, 'check_nodes'), \
                patch.dict(os.environ, {'BIREN_ALLOW_FOREIGN_OCCUPANCY': allow}):
            return function({'expected_device_ids': [2]}, [2], commands, Path(tmp) / 'check')

    def test_shared_authorization_records_real_handles(self):
        for reading in (self.idle, self.busy):
            result = self.inspect(reading, reading)
            self.assertTrue(result['foreign_occupancy_observed'])
            self.assertEqual([owner['pid'] for owner in result['holders']['2']], [321, 457])
            self.assertFalse(result['readonly_observers'])
        with self.assertRaises(RuntimeError):
            self.inspect(self.idle, self.idle, allow='0')

    def test_shared_authorization_cannot_hide_failed_handle_check(self):
        for invalid in (dict(self.handles, stdout='bad'), dict(self.handles, returncode=1),
                        dict(self.handles, stderr='permission denied')):
            with self.subTest(result=invalid), self.assertRaises(RuntimeError):
                self.inspect(self.idle, self.idle, handles=invalid)

    def test_health_is_required_in_both_snapshots_even_when_shared(self):
        for field in range(8, 14):
            columns = self.idle.split(',')
            columns[field] = 'N/A'
            bad = ','.join(columns)
            for machine, card in ((bad, self.idle), (self.idle, bad)):
                with self.subTest(machine=machine, card=card), self.assertRaisesRegex(RuntimeError, 'telemetry'):
                    self.inspect(machine, card)

    def test_invalid_uuid_and_numeric_health_are_rejected(self):
        for bad in (self.idle.replace(U1, 'N/A'), self.idle.replace('1100', '-1'),
                    self.idle.replace('119,', 'nan,')):
            with self.subTest(reading=bad), self.assertRaises((RuntimeError, ValueError)):
                self.inspect(bad, bad)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Toolkit requires Linux host executors')
    def test_toolkit_never_inherits_base_sharing(self):
        clear = {'returncode': 1, 'stdout': '', 'stderr': ''}
        for machine, card in ((self.busy, self.idle), (self.idle, self.busy)):
            for allow in ('0', '1'):
                with self.assertRaisesRegex(RuntimeError, 'occupied'):
                    self.inspect(machine, card, allow=allow, toolkit=True, handles=clear)
        with self.assertRaises(RuntimeError):
            self.inspect(self.idle, self.idle, toolkit=True)
        result = self.inspect(self.idle, self.idle, toolkit=True, handles=clear)
        self.assertFalse(result['foreign_handles_authorized'])


class BirenMonitorTests(unittest.TestCase):
    def test_missing_activity_is_partial_but_zero_is_a_valid_sample(self):
        targets = targets_pair()
        monitor = UsageMonitor(targets, commands=FakeCommands(CSV.replace(', 3, 34,', ', N/A, 34,')))
        for _ in range(10):
            monitor.collect_once()
        self.assertEqual(monitor.samples[0]['values']['utilization_percent'], 0)
        self.assertEqual(monitor.samples[1]['values']['used_memory_mib'], 640)
        self.assertIn('utilization_percent', monitor.samples[1]['telemetry_unavailable'])
        self.assertNotIn('utilization_percent', monitor.samples[1]['values'])
        windows = [dict(role='measurement', device_id=t['device_id'], started_offset_s=0.0,
                        finished_offset_s=2.0) for t in targets]
        with tempfile.TemporaryDirectory() as tmp:
            result = monitor.finish(Path(tmp), Path(tmp) / 'monitor', windows, [])
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(result['primary_sample_counts_by_target'],
                         {targets[0]['device_id']: 10, targets[1]['device_id']: 0})

    def test_query_parses_two_cards_with_identity_and_telemetry(self):
        from base.vendors.biren.preflight import parse_query
        rows = parse_query(CSV)
        self.assertEqual([row['host_physical_id'] for row in rows], [1, 2])
        self.assertEqual(rows[0]['uuid'], U0)
        self.assertEqual(rows[1]['used_memory_mib'], 640)
        self.assertEqual(rows[0]['host_device_node'], '/dev/biren/card_1')
        self.assertEqual(rows[1]['temperature_c'], 34.0)
        self.assertEqual(rows[0]['power_limit_w'], 550.0)

    def test_collect_once_parses_one_query_per_round(self):
        monitor = UsageMonitor(targets_pair(), commands=FakeCommands(CSV))
        monitor.collect_once()
        self.assertEqual([sample['valid'] for sample in monitor.samples], [True, True])
        self.assertEqual(monitor.samples[0]['values']['used_memory_mib'], 64)
        self.assertEqual(monitor.samples[1]['values']['utilization_percent'], 3)
        self.assertEqual(len(monitor.raw_records), 1)

    def test_duplicate_rows_or_pci_drift_cannot_count_as_healthy(self):
        for raw in (CSV + CSV, CSV.replace('63:00.0', '73:00.0')):
            monitor = UsageMonitor([targets_pair()[1]], commands=FakeCommands(raw))
            monitor.collect_once()
            self.assertFalse(monitor.samples[0]['valid'])

    def test_stale_target_identity_invalidates_only_that_target(self):
        stale = [dict(targets_pair()[0], uuid='RX000000000'), targets_pair()[1]]
        monitor = UsageMonitor(stale, commands=FakeCommands(CSV))
        monitor.collect_once()
        self.assertFalse(monitor.samples[0]['valid'])
        self.assertIn('identity', monitor.samples[0]['error'])
        self.assertTrue(monitor.samples[1]['valid'])

    def test_finish_records_schema_two_summary(self):
        monitor = UsageMonitor(targets_pair(), commands=FakeCommands(CSV))
        windows = [{'role': 'measurement', 'device_id': target['device_id'],
                    'started_offset_s': 0.0, 'finished_offset_s': 2.0} for target in targets_pair()]
        for _ in range(10):
            monitor.collect_once()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = monitor.finish(root, root / 'monitor', windows, [])
            self.assertEqual(result['status'], 'passed')
            self.assertEqual(result['vendor'], 'biren')
            self.assertEqual(result['schema_version'], 2)
            self.assertEqual(result['primary_sample_counts_by_target'], {t['device_id']: 10 for t in targets_pair()})
            self.assertTrue((root / 'monitor/summary.json').exists())


class BirenBindingTests(unittest.TestCase):
    def test_binding_records_join_uuids_without_guessing_order(self):
        devices = [device_record(1, U0, '00000000:05:00.0'), device_record(2, U1, '00000000:63:00.0')]
        records = binding_records(devices, [U0, U1])
        self.assertEqual([r['framework_local_rank'] for r in records], [0, 1])
        self.assertEqual([r['framework_logical_id'] for r in records], [0, 1])
        self.assertEqual([r['framework_device_name'] for r in records], ['supa:0', 'supa:1'])
        self.assertEqual([r['resource_key'] for r in records], ['biren/' + U0, 'biren/' + U1])
        self.assertEqual(records[0]['container_device_node'], '/dev/biren/card_1')

    def test_binding_records_follow_observed_order(self):
        devices = [device_record(1, U0, '00000000:05:00.0'), device_record(2, U1, '00000000:63:00.0')]
        records = binding_records(devices, [U1, U0])
        self.assertEqual([r['framework_logical_id'] for r in records], [1, 0])
        self.assertEqual([r['framework_device_name'] for r in records], ['supa:1', 'supa:0'])

    def test_binding_records_reject_ambiguous_or_drifting_evidence(self):
        devices = [device_record(1, U0, '00000000:05:00.0'), device_record(2, U1, '00000000:63:00.0')]
        for observed in ([U0, U0], [U0], [U0, 'ZZZ'], []):
            with self.subTest(observed=observed), self.assertRaises(ValueError):
                binding_records(devices, observed)
        drifted = [device_record(1, U0, '00000000:05:00.0'),
                   dict(device_record(2, U1, '00000000:63:00.0'), device_minor=7)]
        with self.assertRaises(ValueError):
            binding_records(drifted, [U0, U1])


class BirenProviderTests(unittest.TestCase):
    def load_config(self):
        return json.loads((BASE / 'configs/biren_brn_torch280.yaml').read_text())

    def test_registry_registers_biren(self):
        self.assertIn('biren', PROVIDERS)
        self.assertIsInstance(get_provider('biren'), BirenProvider)

    def test_config_contract_accepts_draft_and_rejects_drift(self):
        config = self.load_config()
        BirenProvider().validate_config(config)
        mutations = [{'chip': 'PPU'}, {'shm_size': '128m'}, {'required_devices': ['/dev/alixpu']},
                     {'runtime_environment': {'USE_FLAGGEMS': '0'}}, {'host_mounts': ['/data']},
                     {'requires_privileged_root': True}]
        for mutation in mutations:
            with self.subTest(mutation=mutation), self.assertRaises(ConfigurationError):
                BirenProvider().validate_config({**config, **mutation})

    def test_registered_precisions_and_closed_selector_gate(self):
        provider = BirenProvider()
        # 2026-12-01 BR_0 evidence: FP32 and BF16 pass the verified contract;
        # fp16/fp64/tf32/int8 stay unregistered behind the same gate.
        self.assertEqual(PERFORMANCE_CASES,
                         ('computation-FP32:BR166', 'computation-BF16:BR166',
                          'interconnect-MPI_intraserver:BR166',
                          'interconnect-P2P_intraserver:BR166'))

        def request(case):
            return type('R', (), {'case': case, 'allow_privileged_root': False,
                                  'context': type('C', (), {'timeout': 300, 'result_root': None})(),
                                  'result_dir': None, 'nproc_per_node': None})()
        for case in PERFORMANCE_CASES:
            if case.startswith('computation-'):
                config = computation_config(case.split('-')[1].split(':')[0], 'native-supa')
            else:
                config = dict(Melements=1, WARMUP=1, ITERS=10, DTYPE='float32',
                              DIST_BACKEND='cpu:gloo,supa:sccl', IMPLEMENTATION='native-supa')
            provider.validate_benchmark(request(case), {'merged_config': config})
            with self.assertRaises(ConfigurationError):
                provider.validate_benchmark(request(case), {
                    'merged_config': dict(config, IMPLEMENTATION='native-xpytorch')})
        for case in ('computation-FP16:BR166', 'computation-FP64:BR166',
                     'computation-TF32:BR166', 'computation-INT8:BR166'):
            with self.subTest(case=case), self.assertRaises(ConfigurationError):
                provider.validate_benchmark(request(case), {})

    def test_monitor_contract_and_targets(self):
        provider = BirenProvider()
        policy = provider.monitor_policy(True)
        self.assertEqual(policy['target_resource'], 'biren-device')
        self.assertEqual(policy['required_samples_per_target'], 10)
        host = {'devices': [device_record(1, U0, '00000000:05:00.0'), device_record(2, U1, '00000000:63:00.0')]}
        targets = provider.monitor_targets(host)
        self.assertEqual([target['device_id'] for target in targets], ['biren/' + U0, 'biren/' + U1])
        self.assertIsInstance(provider.create_monitor(targets), UsageMonitor)
        container_policy = provider.container_policy(self.load_config())
        self.assertEqual(container_policy['cap_drop'], ['ALL'])
        self.assertFalse(container_policy['privileged_root'])

    def test_selection_contract_requires_physical_ids(self):
        provider = BirenProvider()
        recorded = []

        class FakeContext:
            physical_device_ids = [1]

            @classmethod
            def validate(cls, require_selection=False):
                recorded.append(require_selection)

        provider.validate_selection(FakeContext)
        self.assertEqual(recorded, [True])
        legacy = type('LegacyContext', (), {
            'physical_device_ids': None,
            'validate': lambda self, require_selection=False: None})()
        with self.assertRaises(ConfigurationError):
            provider.validate_selection(legacy)

    def test_container_methods_produce_bounded_contract(self):
        provider = BirenProvider()
        self.assertEqual(provider.code_identity_files(),
                         ('configs/biren_brn_torch280.yaml', 'vendors/biren/runtime_bootstrap.sh'))
        self.assertTrue((BASE / 'configs/biren_brn_torch280.yaml').is_file())
        self.assertTrue((BASE / 'vendors/biren/runtime_bootstrap.sh').is_file())
        host = {'devices': [device_record(1, U0, '00000000:05:00.0')]}
        lease = provider.lease_spec(host)
        self.assertEqual(lease['resource_keys'], ['biren/' + U0])
        arguments, expected = provider.probe_spec(BASE, BASE / 'result-tmp', self.load_config(), host,
                                                  'sha256:' + '0' * 64)
        self.assertIn('/dev/biren/card_1:/dev/biren/card_1:rwm', arguments)
        self.assertIn('/dev/biren-m:/dev/biren-m:rwm', arguments)
        self.assertEqual(expected['network'], 'none')
        self.assertIn('--network=none', arguments)
        self.assertIn('/workspace/FlagPerf/base/vendors/biren/runtime_bootstrap.sh', arguments)

    def test_driver_module_parses_without_a_device_stack(self):
        # The driver imports torch at module level (same as thead/kunlunxin),
        # so a no-torch host cannot execute it; syntax and routing stay testable.
        import ast
        source = (BASE / 'benchmarks/drivers/biren.py').read_text(encoding='utf-8')
        ast.parse(source)
        self.assertIn('def evidence(', source)
        self.assertIn('torch.supa', source)
        utils = (BASE / 'benchmarks/drivers/utils.py').read_text(encoding='utf-8')
        for expected in ('from . import biren', 'biren.initialize()', 'biren.synchronize()', 'biren.set_float32()'):
            self.assertIn(expected, utils)

    def test_runtime_manifest_and_lock_are_consistent(self):
        from base.vendors.biren import runtime
        lock = runtime.load_lock()
        self.assertEqual(lock['packages']['torch'], '2.8.0')
        manifest = json.loads((runtime.PROFILE / 'image-manifest.json').read_text())
        runtime.validate_manifest(manifest)
        self.assertEqual(manifest['vendor'], 'biren')
        self.assertEqual(manifest['chip'], 'BR166')
        self.assertEqual(manifest['release_stage'], 'candidate')
        self.assertFalse(manifest['validated'])

    def test_identity_helpers_reject_drift(self):
        for bad in ('', 'has space', None):
            with self.subTest(uuid=bad), self.assertRaises(ValueError):
                validate_uuid(bad)
        for bad in ('05:00.0', '00000000-05-00.0', '00000000:05:00.8'):
            with self.subTest(bdf=bad), self.assertRaises(ValueError):
                validate_pci_bdf(bad)


if __name__ == '__main__':unittest.main()
