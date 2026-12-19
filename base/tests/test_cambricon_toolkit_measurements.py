# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""CPU exercises of the MLU590 Toolkit. No CNRT installation or device needed."""
import ctypes as C
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toolkits._common.cambricon.MLU590 import contract, evidence_runner, measure_child as child, report
from toolkits._common.cambricon.MLU590.evidence import write_json
from toolkits._common.cambricon.MLU590.cnapi import CnrtError, CnrtRuntime, CNRT_D2H, CNRT_H2D, CNRT_D2D


SLOTS = [{'host_physical_id': 5, 'local_index': 0}, {'host_physical_id': 7, 'local_index': 1}]
P2P = 'interconnect-P2P_intraserver'
POINT = dict(mode='bi-write', source=7, destination=5, bytes=512)
SETTINGS = dict(transfer_samples=5, latency_samples=5, p2p_samples=5, command_timeout=60)


def plan(point, case, warmup=1, minimum_seconds=0):
    samples, _, multiplier = evidence_runner.samples_for(case, point, SETTINGS)
    return dict(case=case, point_kind='h2d' if 'h2d' in case else 'd2h',
                repeat_count=1, warmup=warmup, samples=samples, payload_multiplier=multiplier,
                minimum_seconds=minimum_seconds)


class MemoryRuntime(CnrtRuntime):
    """Use real host buffers and check device ownership on every CNRT operation."""
    def __init__(self):
        self.local = threading.local()
        self.buffers = {}
        self.peer_log = []

    def current_device(self):
        return getattr(self.local, 'device', 3)

    def set_device(self, ordinal):
        self.local.device = ordinal

    def malloc_device(self, size):
        buf = C.create_string_buffer(size)
        ptr = C.cast(buf, C.c_void_p)
        self.buffers[ptr.value] = self.current_device()
        return ptr

    def malloc_host(self, size):
        return C.cast(C.create_string_buffer(size), C.c_void_p)

    def free(self, ptr):
        assert self.buffers.pop(ptr.value) == self.current_device()

    def memset(self, ptr, byte, size):
        assert self.buffers[ptr.value] == self.current_device()
        C.memset(ptr, byte, size)

    def memcpy(self, dst, src, size, kind):
        if kind != CNRT_D2H:
            assert self.buffers[dst.value] == self.current_device()
        if kind != CNRT_H2D:
            assert self.buffers[src.value] == self.current_device()
        C.memmove(dst, src, size)

    def memcpy_peer(self, dst, dst_ordinal, src, src_ordinal, size):
        assert self.buffers[src.value] == src_ordinal
        assert self.buffers[dst.value] == dst_ordinal
        self.peer_log.append((src_ordinal, dst_ordinal, self.current_device(), size))
        C.memmove(dst, src, size)

    def device_synchronize(self):
        pass


class MeasurementTests(unittest.TestCase):
    def test_report_uses_recorded_measurement_revision(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / 'summary.json', {'suite': contract.SUITE})
            write_json(root / 'toolkit-evidence/manifest.json', {'schema_version': 1, 'cases': {}})
            report.generate(root)
            self.assertIn('历史测量说明', (root / 'report.md').read_text(encoding='utf-8'))
            write_json(root / 'toolkit-evidence/toolkit-contract.json', contract.contract_record({}))
            report.generate(root)
            text = (root / 'report.md').read_text(encoding='utf-8')
            self.assertNotIn('历史测量说明', text)
            self.assertIn('0xFF', text)

    def test_native_status_is_checked_once_and_fails_closed(self):
        CnrtRuntime.check(0, 'copy')
        for rc in (None, 1, -2, False):
            with self.assertRaisesRegex(CnrtError, 'copy failed'):
                CnrtRuntime.check(rc, 'copy')

    def test_dma_records_are_reproducible_for_all_modes(self):
        for case in contract.CASES:
            for point in contract.case_points(case, [7, 5]):
                if point['mode'] == 'capacity-query':
                    continue
                point['bytes'] = 512
                with self.subTest(case=case, point=point):
                    spec = plan(point, case)
                    runtime = MemoryRuntime()
                    if 'P2P' in case:
                        record = child.run_p2p(runtime, point, spec, SLOTS, 1)
                        if point['mode'] == 'uni-read':
                            self.assertTrue(all(dst == initiator for _, dst, initiator, n
                                                in runtime.peer_log if n == 512))
                    elif 'main_memory' in case:
                        record = child.run_d2d(runtime, point, spec, SLOTS, 1)
                    else:
                        record = child.run_transfer(runtime, point, spec, SLOTS[1:], 1)
                    record['identity'] = {'uuid_matches': True}
                    contract.validate_sample_record(record, point, 5, case=case)
                    metric = contract.metric_from_record(record, case, 0)
                    self.assertEqual(metric['verification'], 'child-readback')
                    self.assertEqual(record['unit'], metric['unit'])

    def test_noop_after_successful_warmup_fails_for_transfer_and_d2d(self):
        for case, direction in [('interconnect-d2h', CNRT_D2H), ('interconnect-h2d', CNRT_H2D),
                                ('interconnect-d2h-latency', CNRT_D2H), ('interconnect-h2d-latency', CNRT_H2D),
                                ('main_memory-bandwidth', CNRT_D2D)]:
            modes = ('d2d-runtime',) if direction == CNRT_D2D else contract.LATENCY_MODES
            for mode in modes:
                with self.subTest(case=case, mode=mode):
                    runtime = MemoryRuntime()
                    warmed = False

                    def copy(dst, src, size, kind):
                        nonlocal warmed
                        if kind == direction:
                            if warmed:
                                return
                            warmed = True
                        MemoryRuntime.memcpy(runtime, dst, src, size, kind)

                    runtime.memcpy = copy
                    point = dict(mode=mode, source=5, bytes=512)
                    fn = child.run_d2d if direction == CNRT_D2D else child.run_transfer
                    with self.assertRaisesRegex(CnrtError, 'readback differs'):
                        fn(runtime, point, plan(point, case), SLOTS, 1)

    def test_missing_second_sample_cannot_reuse_a_successful_first_sample(self):
        for case in contract.CASES:
            for point in contract.case_points(case, [7, 5]):
                if point['mode'] == 'capacity-query':
                    continue
                with self.subTest(case=case, point=point):
                    point['bytes'] = 512
                    spec = plan(point, case, warmup=0)
                    rt = MemoryRuntime()
                    peer = 'P2P' in case
                    d2d = 'main_memory' in case
                    fn = child.run_p2p if peer else (child.run_d2d if d2d else child.run_transfer)
                    direction = CNRT_D2D if d2d else CNRT_H2D if 'h2d' in case else CNRT_D2H
                    method = 'memcpy_peer' if peer else 'memcpy'
                    original = getattr(rt, method)
                    count = 0

                    def drop_second(*args):
                        nonlocal count
                        # Skip the 16-byte peer probes. For bi-write, drop only the reverse leg.
                        selected = ((args[-1] == 512 and (point['mode'] != 'bi-write' or args[3] == 0))
                                    if peer else args[-1] == direction)
                        if selected:
                            count += 1
                            if count == 2:
                                return
                        original(*args)

                    setattr(rt, method, drop_second)
                    with self.assertRaisesRegex(CnrtError, 'readback differs'):
                        fn(rt, point, spec, SLOTS, 1)

    def test_peer_probe_frees_each_allocation_on_its_own_device(self):
        rt = MemoryRuntime()
        rt.peer_access_check(1, 0)
        self.assertEqual(rt.peer_log, [(1, 0, 1, 16)])
        with patch.object(rt, 'memcpy_peer', return_value=None), self.assertRaises(CnrtError):
            rt.peer_access_check(0, 1)
        self.assertEqual(rt.current_device(), 3)
        self.assertFalse(rt.buffers)

    def test_bi_write_verifies_both_independent_payloads_after_warmup(self):
        rt = MemoryRuntime()
        touched = False

        def noop_reverse(dst, dst_ordinal, src, src_ordinal, size):
            nonlocal touched
            if src_ordinal == 0 and size == 512:
                if touched:
                    return
                touched = True
            MemoryRuntime.memcpy_peer(rt, dst, dst_ordinal, src, src_ordinal, size)

        rt.memcpy_peer = noop_reverse
        with self.assertRaisesRegex(CnrtError, 'readback differs'):
            child.run_p2p(rt, POINT, plan(POINT, P2P), SLOTS, 1)
        self.assertEqual(len(rt.buffers), 4)

    def test_bi_write_pairs_each_iteration_and_enforces_both_floors(self):
        # One warmup, then five samples to meet the time floor despite a count of two.
        durations = {1: iter([17, 1, 100, 1, 100, 1]), 0: iter([19, 100, 1, 100, 1, 1])}
        real_copy = child._p2p_copy

        def scripted(rt, copy, initiator, barrier):
            real_copy(rt, copy, initiator, barrier)
            return next(durations[initiator])

        spec = plan(POINT, P2P, minimum_seconds=1)
        spec['samples'] = 2
        ticks = [1000 + 200000000 * i for i in range(6)]
        with patch.object(child.time, 'monotonic_ns', side_effect=ticks), patch.object(child, '_p2p_copy', scripted):
            record = child.run_p2p(MemoryRuntime(), POINT, spec, SLOTS, 1)
        self.assertEqual(record['samples_ns'], [100, 100, 100, 100, 1])
        self.assertEqual(record['payload_multiplier'], 2)
        self.assertEqual(record['value'], 2 * 512 / 100)
        record['identity'] = {'uuid_matches': True}
        contract.validate_sample_record(record, POINT, 2, case=P2P, minimum_seconds=1)
        for invalid in (dict(payload_multiplier=1), dict(value=5.12), dict(data_verified=False), dict(verified_samples=1),
                        dict(finished_monotonic_ns=ticks[-1] - 1), dict(unit='ns'), dict(payload_bytes=32)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                contract.validate_sample_record({**record, **invalid}, POINT, 2, case=P2P, minimum_seconds=1)

    def test_bi_write_propagates_worker_failure_before_or_after_barrier(self):
        main = threading.current_thread()
        for method in ('set_device', 'memcpy_peer'):
            with self.subTest(method=method):
                rt = MemoryRuntime()
                original = getattr(rt, method)

                def fail_in_thread(*args):
                    if threading.current_thread() is not main:
                        raise CnrtError('reverse failed')
                    return original(*args)

                with patch.object(rt, method, fail_in_thread), self.assertRaisesRegex(CnrtError, 'reverse failed'):
                    child.run_p2p(rt, POINT, plan(POINT, P2P), SLOTS, 1)


if __name__ == '__main__':
    unittest.main()
