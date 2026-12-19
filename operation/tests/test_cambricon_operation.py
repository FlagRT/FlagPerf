# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""CPU-only cambricon Operation contracts: correlation, dispatch, adapter gates."""
import importlib.util
import shlex
import subprocess
import tempfile
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from runtime import cli
from runtime.evidence import is_within, read, sha, write
from runtime.reporting import replay_command
from vendors import get_vendor
from vendors.compat import Adapter as LegacyAdapter
from vendors.cambricon import dispatch, profiling, trace
from vendors.cambricon.adapter import Adapter as CambriconAdapter


def kernel_row(corr, ts, dur=1000, device=0):
    return {'ph': 'X', 'cat': 'kernel', 'name': 'MLUKernel%d' % corr, 'ts': str(ts), 'dur': str(dur),
            'pid': 0, 'tid': 1, 'args': {'correlation': corr, 'device': device, 'stream': 1}}


def launch_row(corr, ts, dur=500, pid=1, tid=1):
    return {'ph': 'X', 'cat': 'privateuse1_runtime', 'name': 'cnInvokeKernel', 'ts': str(ts), 'dur': str(dur),
            'pid': pid, 'tid': tid, 'args': {'correlation': corr}}


def flow(kind, corr, ts, pid, tid):
    return {'ph': kind, 'cat': 'ac2g', 'id': corr, 'ts': str(ts), 'pid': pid, 'tid': tid, 'args': {}}


def marker(name, ts, dur=100000):
    return {'ph': 'X', 'cat': 'user_annotation', 'name': name, 'ts': str(ts), 'dur': str(dur), 'pid': 1, 'tid': 1}


def well_formed_trace(count=2):
    events = []
    for i in range(count):
        base = 100000 + i * 100000
        events.append(marker('operation_target_%d' % i, base, 90000))
        events.append(launch_row(i, base + 1000))
        events.append(flow('s', i, base + 1000, 1, 1))
        events.append(kernel_row(i, base + 2000))
        events.append(flow('f', i, base + 2000, 0, 1))
    return events


class TraceCorrelationTests(unittest.TestCase):
    def test_well_formed_trace_measures_per_call_kernels(self):
        result = trace.analyze_events(well_formed_trace(2), 0, count=2)
        self.assertEqual(result['status'], 'measured')
        self.assertEqual(result['kernel_count'], 2)
        self.assertEqual([c['kernel_count'] for c in result['calls']], [1, 1])
        self.assertGreater(result['calls'][0]['device_union_us'], 0.0)

    def test_missing_target_window_is_partial(self):
        events = well_formed_trace(2)
        events = [e for e in events if e.get('name') != 'operation_target_1']
        result = trace.analyze_events(events, 0, count=2)
        self.assertEqual(result['status'], 'partial')
        self.assertIn('target window', result['reason'])

    def test_missing_s_flow_excludes_the_launch(self):
        events = [e for e in well_formed_trace(1) if not (e.get('cat') == 'ac2g' and e.get('ph') == 's')]
        result = trace.analyze_events(events, 0, count=1)
        self.assertEqual(result['status'], 'partial')

    def test_kernel_on_wrong_device_is_partial(self):
        events = []
        for i, dev in enumerate((0, 1)):
            base = 100000 + i * 100000
            events += [marker('operation_target_%d' % i, base, 90000),
                       launch_row(i, base + 1000), flow('s', i, base + 1000, 1, 1),
                       kernel_row(i, base + 2000, device=dev), flow('f', i, base + 2000, 0, 1)]
        result = trace.analyze_events(events, 0, count=2)
        self.assertEqual(result['status'], 'partial')
        self.assertIn('wrong device', result['reason'])

    def test_sync_row_without_s_flow_is_not_a_launch(self):
        events = well_formed_trace(1)
        events.append({'ph': 'X', 'cat': 'privateuse1_runtime', 'name': 'cnrtSyncDevice',
                       'ts': '95000', 'dur': '10', 'pid': 1, 'tid': 1,
                       'args': {'correlation': 99}})
        events.append(flow('f', 99, 95000, 1, 1))
        result = trace.analyze_events(events, 0, count=1)
        self.assertEqual(result['status'], 'measured')

    def test_boolean_timestamp_is_rejected(self):
        events = well_formed_trace(1)
        events[0] = dict(events[0], ts=True)
        result = trace.analyze_events(events, 0, count=1)
        self.assertEqual(result['status'], 'partial')


def dispatch_rows():
    return [{'index': 0, 'op': 'aten::mm', 'device_input': True, 'device_output': True, 'cpu_transfer': False},
            {'index': 1, 'op': 'aten::empty', 'device_input': True, 'device_output': True, 'cpu_transfer': False}]


def dispatch_events():
    events = [marker('mlu_target_first_0', 100000, 90000)]
    events += [marker('mlu_dispatch_0', 101000, 8000),
               launch_row(0, 101500), flow('s', 0, 101500, 1, 1),
               kernel_row(0, 102000), flow('f', 0, 102000, 0, 1)]
    events += [marker('mlu_dispatch_1', 110000, 8000),
               launch_row(7, 110500), flow('s', 7, 110500, 1, 1),
               kernel_row(7, 111000), flow('f', 7, 111000, 0, 1)]
    return events


class DispatchAnalysisTests(unittest.TestCase):
    def test_complete_attribution_passes(self):
        result = dispatch.analyze_dispatch(dispatch_events(), dispatch_rows(), 0, 'first')
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(result['computations'][0]['correlations'], [0])
        self.assertEqual(result['unattributed_computation_correlations'], [])

    def test_copy_launch_cannot_stand_in_for_mm(self):
        for source in ('kernel', 'cpu', 'inner-marker'):
            events = dispatch_events()
            if source == 'kernel':
                events[4]['name'] = 'copy_kernel'
            elif source == 'cpu':
                events.append(dict(marker('aten::copy_', 101100, 1400), cat='cpu_op'))
            else:
                events[-5].update(ts=101100, dur=1400)
            result = dispatch.analyze_dispatch(events, dispatch_rows(), 0, 'first', case='mm')
            self.assertEqual(result['status'], 'partial')
            self.assertIn(0, result['missing_device_computations'])

    def test_copy_on_another_thread_does_not_hide_compute(self):
        events = dispatch_events() + [dict(marker('aten::copy_', 101100, 1400), cat='cpu_op', tid=9)]
        result = dispatch.analyze_dispatch(events, dispatch_rows(), 0, 'first')
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(result['preparation_correlations'], [7])

    def test_only_known_metadata_reads_are_exempt(self):
        for name in ('numel', 'get.requires_grad', 'get.shape', 'get.device', 'get.dtype', 'get.unknown'):
            rows = dispatch_rows() + [dict(index=2, op=name, device_input=True, device_output=False,
                                           cpu_transfer=False)]
            result = dispatch.analyze_dispatch(dispatch_events(), rows, 0, 'first')
            self.assertEqual(result['status'], 'partial' if name == 'get.unknown' else 'passed')

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'requires CPU PyTorch for meta tensors')
    def test_backward_probe_uses_only_tensor_computations_for_attribution(self):
        import torch
        from runtime import catalog, worker
        cases = ['cross_entropy_loss', 'native_dropout', 'native_group_norm', 'relu',
                 'sigmoid', 'tanh', 'log_softmax', 'softmax', 'silu']
        adapter = Mock(device=torch.device('meta'))
        for task in catalog.expand(cases, ['FP32'], profile='smoke'):
            with self.subTest(case=task['case']), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                fn, inputs, bp, _ = worker.build(dict(task, vendor='cambricon', seed=2026))
                self.assertTrue(bp)
                inputs = worker.map_tensors(inputs, lambda x: x.to('meta'))
                if isinstance(fn, torch.nn.Module):
                    fn = fn.to('meta')
                observer = Mock(case=task['case'], dtype='FP32')
                observer.dispatch = {}
                with patch.object(torch.profiler, 'profile') as profile:
                    profile.return_value.__enter__.return_value.export_chrome_trace.side_effect = (
                        lambda path: write(Path(path), {'traceEvents': []}))
                    with dispatch.capture(root, adapter, observer, 'first'):
                        worker.invocation(fn, inputs, bp, nonzero=True)
                rows = read(root / 'route-first-dispatch.json')['operations']
                self.assertIn('get.requires_grad', [r['op'] for r in rows])
                events = [marker('mlu_target_first_0', 0, 1000000)]
                for row in rows:
                    if row['device_input'] and row['device_output']:
                        i = row['index']
                        start = 10000 * (i + 1)
                        events += [marker('mlu_dispatch_' + str(i), start, 4000),
                                   launch_row(i, start + 100), flow('s', i, start + 100, 1, 1),
                                   kernel_row(i, start + 800), flow('f', i, start + 800, 0, 1)]
                result = dispatch.analyze_dispatch(events, rows, 0, 'first')
                self.assertEqual(result['status'], 'passed', result.get('missing_device_computations'))

    def test_unattributed_kernel_keeps_partial(self):
        events = dispatch_events()
        events += [launch_row(42, 150000), flow('s', 42, 150000, 1, 1),
                   kernel_row(42, 150500), flow('f', 42, 150500, 0, 1)]
        result = dispatch.analyze_dispatch(events, dispatch_rows(), 0, 'first')
        self.assertEqual(result['status'], 'partial')
        self.assertIn('outside observed computation', result['reason'])

    def test_cpu_fallback_fails(self):
        rows = [{'index': 0, 'op': 'mm', 'device_input': True, 'device_output': True, 'cpu_transfer': True}]
        result = dispatch.analyze_dispatch(dispatch_events(), rows, 0, 'first')
        self.assertEqual(result['status'], 'failed')

    def test_metadata_ops_never_qualify_as_computations(self):
        rows = [{'index': 0, 'op': 'aten::view', 'device_input': True, 'device_output': True, 'cpu_transfer': False}]
        result = dispatch.analyze_dispatch(dispatch_events(), rows, 0, 'first')
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(result['computations'], [])


class AdapterGateTests(unittest.TestCase):
    def setUp(self):
        self.adapter = CambriconAdapter()

    def test_runtime_profile_is_required_on_run_args(self):
        args = Mock()
        args.runtime_profile = None
        args.allow_privileged_root = False
        args.container_device = None
        args.mount = None
        with self.assertRaises(ValueError):
            self.adapter.validate_options(args, [0])

    def test_wrong_profile_is_rejected(self):
        args = Mock()
        args.runtime_profile = 'torch280-brn'
        args.allow_privileged_root = False
        args.container_device = None
        args.mount = None
        with self.assertRaises(ValueError):
            self.adapter.validate_options(args, [0])

    def test_correct_profile_passes(self):
        args = Mock()
        args.runtime_profile = 'torch210-mlu'
        args.allow_privileged_root = False
        args.container_device = None
        args.mount = None
        self.adapter.validate_options(args, [0])  # must not raise

    def test_cpu_and_device_workers_record_the_same_recovery_labels(self):
        session = Mock()
        session.recovery_labels.return_value = ['--label', 'fixture=card1']
        session.binding.return_value = {'host_device_node': '/dev/cambricon_dev1'}
        self.adapter.host_session = session
        cpu = self.adapter.cpu_docker_options(None)
        device = self.adapter.docker_options(1, None)
        self.assertEqual(cpu[:2], session.recovery_labels.return_value)
        self.assertEqual(device[:2], session.recovery_labels.return_value)
        self.assertNotIn('--device', cpu)
        self.assertIn('--device', device)
        self.assertIn('recovery.py', [p.name for p in self.adapter.snapshot_paths()])

    def test_device_ids_bounded(self):
        args = Mock()
        args.runtime_profile = 'torch210-mlu'
        args.allow_privileged_root = False
        args.container_device = None
        args.mount = None
        with self.assertRaises(ValueError):
            self.adapter.validate_options(args, [9])


class RegistryAndReplayTests(unittest.TestCase):
    def test_legacy_report_can_be_imported_from_checkout_root(self):
        subprocess.run([sys.executable, '-B', '-S', '-c', 'from operation.legacy.report_v1 import report'],
                       cwd=BASE.parent, check=True)

    def test_local_compatibility_and_profile_authorization(self):
        self.assertIs(type(get_vendor('cambricon')), LegacyAdapter)
        self.assertIs(type(get_vendor('cambricon', 'torch210-mlu')), CambriconAdapter)
        with self.assertRaisesRegex(ValueError, 'unsupported runtime profile'):
            get_vendor('cambricon', 'torch210-ppu')
        args = cli.parser().parse_args(['run', '--vendor', 'cambricon', '--runtime-profile',
                                       'torch210-mlu', '--device-ids', '1', '--execution', 'local'])
        with self.assertRaisesRegex(ValueError, 'allow-candidate-runtime'):
            cli.resolve(args)

    def test_report_replay_options_match_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / 'task'
            work.mkdir()
            for name in ('inputs.pt', 'task.json', 'reference.pt'):
                (work / name).touch()
            write(root / 'summary.json', {'actual_image_id': 'sha256:fixture'})
            for shared in (True, False):
                task = {'vendor': 'cambricon', 'runtime_profile': 'torch210-mlu',
                        'case': 'abs', 'directory': 'task', 'device_id': 1,
                        'runtime_config': {'sharing_policy': 'shared-authorized' if shared else 'exclusive-required'}}
                command, reason = replay_command(root, task)
                self.assertIsNone(reason)
                argv = shlex.split(command)
                args = cli.parser().parse_args(argv[argv.index('diagnose'):])
                self.assertTrue(args.replay)
                self.assertFalse(args.allow_privileged_root)
                self.assertEqual(args.allow_shared_device, shared)
                CambriconAdapter().validate_options(args, [1])

    def test_path_containment_distinguishes_siblings(self):
        root = Path('/evidence')
        self.assertTrue(is_within(root, root))
        self.assertTrue(is_within(root / 'case', root))
        self.assertFalse(is_within(Path('/evidence-old/case'), root))


class NativeReplayTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.tool = self.root / 'cnperf-cli'
        self.tool.touch()
        tool = patch.object(profiling, 'CNPERF', str(self.tool))
        tool.start()
        self.addCleanup(tool.stop)
        self.task = {'case': 'abs', 'dtype': 'FP32', 'oplib': 'nativetorch', 'worker_device': 1,
                     'device_id': 1, 'runtime_config': {'execution': 'local'}, 'profiling_mode': 'full',
                     'case_config': {'WARMUP': 2}}
        write(self.root / 'task.json', self.task)
        (self.root / 'inputs.pt').write_bytes(b'saved inputs')
        self.identity = {'task_sha256': profiling.task_digest(self.task),
                         'device': 'mlu:1', 'input_devices': ['mlu:1'], 'packages': {'torch': '2.10'},
                         'case_sha256': 'fixture', 'input_sha256': sha(self.root / 'inputs.pt'),
                         'runtime_config': self.task['runtime_config'], 'registration': {'oplib': 'nativetorch'},
                         'vendor_runtime': {'framework_observation': {'framework_logical_id': 1, 'uuid': 'CARD1'}}}
        write(self.root / 'measurement.json', self.identity)
        self.folder = self.root / 'profiling' / 'cnperf'
        self.call = Mock()

    def replay(self, command, **kwargs):
        self.assertEqual(command[:2], [str(self.tool), 'record'])
        child = command[command.index('--') + 1:]
        self.assertEqual(child[:3], [sys.executable, '-B', '-S'])
        self.assertEqual(Path(child[3]).name, 'bootstrap.py')
        self.assertEqual(child[4:], ['--root', str(self.folder), '--phase', 'profile-target'])
        self.assertEqual(read(self.folder / 'task.json'), self.task)
        self.assertEqual(sha(self.folder / 'inputs.pt'), self.identity['input_sha256'])
        write(self.folder / 'profile-target-identity.json', self.identity)
        adapter = Mock()
        adapter.device.index = 1
        profiling.target_window(adapter, self.folder, self.task, self.call)
        data = Path(command[command.index('-o') + 1])
        data.mkdir()
        (data / 'capture.bin').write_bytes(b'recording')
        return subprocess.CompletedProcess(command, 0)

    def test_changed_or_unbound_task_is_rejected_before_launch(self):
        self.task['case_config']['WARMUP'] = 10
        write(self.root / 'task.json', self.task)
        with patch.object(profiling.subprocess, 'run') as runner:
            result = profiling.collect_counters(self.root, read(self.root / 'task.json'))
        runner.assert_not_called()
        self.assertTrue(result['execution_error'])
        self.assertIn('measured task', result['reason'])

    def test_candidate_keeps_functional_success_separate_from_qualification(self):
        adapter = CambriconAdapter()
        self.assertEqual(adapter.worker_identity(self.task, False)['task_sha256'], self.identity['task_sha256'])
        item = dict(measurement=self.identity, status='passed',
                    runtime_config=dict(execution='docker', sharing_policy='exclusive-required'))
        adapter.qualify_result(item, self.identity)
        self.assertEqual(item['status'], 'passed')
        self.assertEqual(item['performance_qualification']['status'], 'not-qualified')

    def test_full_replays_original_task_on_nonzero_local_ordinal(self):
        with patch.object(profiling.subprocess, 'run', side_effect=self.replay):
            result = profiling.collect_counters(self.root, self.task)
        self.assertTrue(result['identity_verified'])
        self.assertEqual(result['device'], 1)
        self.assertEqual(self.call.call_count, 2 + 5)
        self.assertEqual(result['files'], {'capture.bin': 9})
        self.assertEqual(result['status'], 'partial')
        self.assertFalse((self.folder / 'counter-target.py').exists())

    def test_mismatched_uuid_prevents_warmup(self):
        self.identity['vendor_runtime']['framework_observation']['uuid'] = 'CARD0'
        with patch.object(profiling.subprocess, 'run', side_effect=self.replay):
            result = profiling.collect_counters(self.root, self.task)
        self.call.assert_not_called()
        self.assertTrue(result['execution_error'])
        self.assertIn('vendor_runtime', result['reason'])

    def test_docker_binding_rejects_other_host_card(self):
        self.task.update(worker_device=0, runtime_config={'execution': 'docker'}, device_binding={'uuid': 'CARD1'})
        self.identity.update(task_sha256=profiling.task_digest(self.task), device='mlu:0', vendor_runtime={'framework_observation': {
            'framework_logical_id': 0, 'host_physical_id': 1, 'uuid': 'CARD0'}})
        write(self.root / 'task.json', self.task)
        write(self.root / 'measurement.json', self.identity)
        with patch.object(profiling.subprocess, 'run') as runner:
            result = profiling.collect_counters(self.root, self.task)
        runner.assert_not_called()
        self.assertTrue(result['execution_error'])

    def test_missing_tool_or_expired_budget_never_starts_a_worker(self):
        with patch.object(profiling.subprocess, 'run') as runner:
            self.assertEqual(profiling.collect_counters(self.root, self.task, timeout=0)['status'], 'skipped')
            self.tool.unlink()
            self.assertEqual(profiling.collect_counters(self.root, self.task)['status'], 'not-supported')
            runner.assert_not_called()

    def test_empty_recording_is_an_error(self):
        def empty(command, **kwargs):
            result = self.replay(command, **kwargs)
            (self.folder / 'cnperf-data' / 'capture.bin').write_bytes(b'')
            return result
        with patch.object(profiling.subprocess, 'run', side_effect=empty):
            result = profiling.collect_counters(self.root, self.task)
        self.assertTrue(result['execution_error'])
        self.assertIn('nonempty', result['reason'])

    def test_nonzero_cnperf_exit_propagates_to_worker_cleanup(self):
        with patch.object(profiling.subprocess, 'run', return_value=subprocess.CompletedProcess([], 3)):
            result = profiling.collect_counters(self.root, self.task)
        self.assertTrue(result['execution_error'])
        self.assertEqual(result['returncode'], 3)
        self.assertNotIn('files', result)

    def test_wrong_completion_ordinal_invalidates_counter_evidence(self):
        def wrong_device(command, **kwargs):
            result = self.replay(command, **kwargs)
            window = self.folder / 'profile-window.json'
            write(window, {**read(window), 'device': 0})
            return result
        with patch.object(profiling.subprocess, 'run', side_effect=wrong_device):
            result = profiling.collect_counters(self.root, self.task)
        self.assertTrue(result['execution_error'])
        self.assertNotIn('identity_verified', result)

    def test_failed_timeline_stops_full_before_cnperf(self):
        with patch.object(profiling.subprocess, 'run', side_effect=subprocess.TimeoutExpired('profile', 1)) as runner:
            profiling.collect(self.root, self.task)
        runner.assert_called_once()
        result = read(self.root / 'profiling.json')
        self.assertTrue(result['execution_error'])
        self.assertEqual(result['native_counters']['status'], 'skipped')


if __name__ == '__main__':
    unittest.main()
