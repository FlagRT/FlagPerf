# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""CPU-only cambricon Operation contracts: correlation, dispatch, adapter gates."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from operation.vendors.cambricon import dispatch, trace
from operation.vendors.cambricon.adapter import Adapter as CambriconAdapter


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

    def test_device_ids_bounded(self):
        args = Mock()
        args.runtime_profile = 'torch210-mlu'
        args.allow_privileged_root = False
        args.container_device = None
        args.mount = None
        with self.assertRaises(ValueError):
            self.adapter.validate_options(args, [9])


if __name__ == '__main__':
    unittest.main()
