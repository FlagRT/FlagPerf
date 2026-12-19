# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Cambricon inference contract and execution-descriptor guards (review M6 + parity)."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flagprof.vendors.cambricon import execution as cambricon_execution

CONTRACTS = ROOT / 'flagprof' / 'vendors' / 'cambricon' / 'contracts'


class ContractLockTests(unittest.TestCase):
    def setUp(self):
        self.contract = json.loads((CONTRACTS / 'v1.json').read_text(encoding='utf-8'))
        self.lock = json.loads((CONTRACTS / 'revisions.lock.json').read_text(encoding='utf-8'))

    def test_lock_sha_matches_the_current_v1_json(self):
        actual = hashlib.sha256((CONTRACTS / 'v1.json').read_bytes()).hexdigest()
        entries = self.lock[str(self.contract['format_version'])]
        match = [e for e in entries if e['revision'] == self.contract['revision']]
        self.assertTrue(match, 'lock has no entry for the contract revision')
        self.assertEqual(match[0]['sha256'], actual)

    def test_host_categories_include_python_function(self):
        # review M6: with_stack captures emit python_function rows; the missing
        # category made modules-preset captures fail unrecognized_track.
        self.assertIn('python_function', self.contract['roles']['host_categories'])

    def test_identity_conditions_name_the_mlu_stack(self):
        by_id = {row['id']: row for row in self.contract['conditions']}
        self.assertEqual(by_id['hardware.model']['allowed'], ['MLU590-M9'])
        self.assertEqual(by_id['collector.version']['allowed'], ['2.10.0+cpu'])

    def test_revision_is_a_positive_int_with_lock_history(self):
        self.assertGreaterEqual(self.contract['revision'], 2)
        self.assertLessEqual(self.contract['revision'], len(
            self.lock[str(self.contract['format_version'])]))


class ExecutionDescriptorTests(unittest.TestCase):
    def test_device_family_and_extension(self):
        self.assertEqual(cambricon_execution.TORCH_DEVICE, 'mlu')
        self.assertEqual(cambricon_execution.TORCH_EXTENSION, 'torch_mlu')

    def test_training_backend_is_the_hybrid_cncl_mapping(self):
        self.assertEqual(cambricon_execution.TRAINING_BACKENDS, {'cncl': 'cpu:gloo,mlu:cncl'})

    def test_visible_devices_env_matches_the_vendor_driver(self):
        self.assertEqual(cambricon_execution.VISIBLE_DEVICES_ENV, 'MLU_VISIBLE_DEVICES')

    def test_model_marker_names_the_verified_hardware(self):
        self.assertIn('MLU590-M9', cambricon_execution.MODEL_MARKERS)


if __name__ == '__main__':
    unittest.main()
