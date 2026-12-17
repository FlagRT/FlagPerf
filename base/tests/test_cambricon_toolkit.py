# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Cambricon toolkit contract guards: honest evidence strings, mode vocabulary.

Regression guards for review finding M2 (Biren verification claims leaked into
cambricon evidence): no Biren symbol or claim may appear in the files that
generate evidence, and the machine-readable contract record must carry the
async-substitution disclosure. Text-level checks so the suite runs on any host
(the executor module imports fcntl and stays Linux-only).
"""
import io
from pathlib import Path
import sys
import unittest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from base.toolkits._common.cambricon.MLU590.contract import (
    ASYNC_SUBSTITUTION, BANDWIDTH_MULTIPLIER, CASES, COMPUTE_CASES, MEMORY_MODES, P2P_VARIANTS,
    SUITE, TRANSFER_MODES, contract_record, metric_from_record,
)

TOOLKIT = BASE / 'toolkits' / '_common' / 'cambricon' / 'MLU590'
BIREN_MARKERS = ('suDeviceGetPCIBusId', 'sublasGemmEx', 'sublasLtMatmul', 'SUBLAS_COMPUTE_32F',
                 'SUPA_R_32F', 'SUBLAS_GEMM_DFALT', 'succl')


def source(relative):
    return io.open(BASE / relative, encoding='utf-8').read()


class ToolkitContractTests(unittest.TestCase):
    def test_suite_identity_is_cambricon(self):
        self.assertEqual(SUITE, 'cambricon-mlu-toolkit')

    def test_data_plane_cases_only(self):
        for case in CASES:
            self.assertNotIn('computation', case)
            self.assertNotIn('gemm', case.lower())

    def test_no_vendor_blas_compute_entry(self):
        self.assertEqual(COMPUTE_CASES, {})

    def test_memory_mode_is_runtime_copy_only(self):
        self.assertEqual(MEMORY_MODES, ('d2d-runtime',))

    def test_transfer_modes_match_the_shared_vocabulary(self):
        self.assertEqual(TRANSFER_MODES, {'interconnect-h2d': ('pageable-sync', 'pinned-async'),
                                          'interconnect-d2h': ('pageable-sync', 'pinned-async')})
        self.assertEqual(BANDWIDTH_MULTIPLIER['d2d-runtime'], 1)
        self.assertEqual(BANDWIDTH_MULTIPLIER['bi-write'], 2)

    def test_p2p_variants_are_the_shared_three(self):
        self.assertEqual(P2P_VARIANTS, ('uni-write', 'uni-read', 'bi-write'))

    def test_contract_record_carries_the_async_substitution(self):
        record = contract_record({'matrix_size': 8192})
        self.assertEqual(record['async_substitution'], ASYNC_SUBSTITUTION)
        self.assertIn('synchronous', ASYNC_SUBSTITUTION.lower())
        self.assertIn('no vendor-BLAS entry is registered',
                      record['excluded_capabilities']['computation-* (all precisions)'])

    def test_contract_record_fp16_registration_is_current(self):
        # The Base side registered FP16 on 2026-12-15 (220.4 TFLOPS); the
        # toolkit exclusion text must not claim FP16 was never probed.
        text = contract_record({})['excluded_capabilities']['computation-* (all precisions)']
        self.assertNotIn('have not been probed', text)
        self.assertIn('FP16', text)

    def test_contract_record_strings_carry_no_biren_symbols(self):
        def all_strings(value):
            if isinstance(value, str):
                yield value
            elif isinstance(value, dict):
                for key, item in value.items():
                    yield from all_strings(key)
                    yield from all_strings(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    yield from all_strings(item)
        for text in all_strings(contract_record({})):
            for marker in BIREN_MARKERS:
                self.assertNotIn(marker, text, marker)

    def test_metric_from_record_labels_p2p_bandwidth_in_gb_s(self):
        record = {'point': {'mode': 'bi-write'}, 'value': 9.5, 'samples_ns': [1, 2]}
        metric = metric_from_record(record, 'interconnect-P2P_intraserver', 256)
        self.assertEqual(metric['unit'], 'GB/s')
        self.assertEqual(metric['field'], 'bandwidth')

    def test_metric_from_record_labels_host_latency_in_ns(self):
        record = {'point': {'mode': 'pageable-sync'}, 'value': 7000, 'samples_ns': [1, 2]}
        metric = metric_from_record(record, 'interconnect-h2d-latency', 256)
        self.assertEqual(metric['unit'], 'ns')


class EvidenceStringTests(unittest.TestCase):
    """The generated evidence must describe the MLU stack, never the Biren one."""

    def test_executor_plan_has_uuid_only_identity_gate(self):
        text = source('executors/cambricon_toolkit.py')
        self.assertNotIn('suDeviceGetPCIBusId', text)
        self.assertNotIn('SUBLAS', text)
        self.assertIn('uuid-only', text)

    def test_runtime_bindings_method_names_no_biren_symbol(self):
        text = source('toolkits/_common/cambricon/MLU590/evidence_runner.py')
        self.assertNotIn('suDeviceGetPCIBusId', text)
        self.assertIn('uuid-only join', text)

    def test_report_describes_the_mlu_data_plane(self):
        text = source('toolkits/_common/cambricon/MLU590/report.py')
        for marker in BIREN_MARKERS:
            self.assertNotIn(marker, text, marker)
        self.assertIn('cnrtMemcpy', text)
        self.assertIn('memcmp', text)
        self.assertIn('无 PCI 查询符号', text)

    def test_report_diagnostics_layer_does_not_claim_pci_or_gemm(self):
        text = source('toolkits/_common/cambricon/MLU590/report.py')
        self.assertNotIn('PCI/UUID', text)
        self.assertNotIn('GEMM 抽样正确性回读', text)
        self.assertIn('UUID 身份对账', text)

    def test_measure_child_has_no_dead_gemm_entry(self):
        text = source('toolkits/_common/cambricon/MLU590/measure_child.py')
        self.assertNotIn('sublasGemmEx', text)
        self.assertNotIn('suSetDevice', text)
        self.assertIn("no vendor-BLAS entry is registered for the MLU590 toolkit", text)


if __name__ == '__main__':
    unittest.main()
