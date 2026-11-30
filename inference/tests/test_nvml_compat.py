# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
# Licensed under the Apache License, Version 2.0.
"""NVML-compat identity matching: target and telemetry must agree on the
exact entity string, so matching is on the UUID body across vendor prefixes.

Pure stdlib (ctypes only); runs under the -S smoke discovery.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flagprof.monitor.reference import bind, resolve_reference
from flagprof.runtime import Attachment
from flagprof.store.manifest import atomic_json, proc_key
from flagprof.telemetry import check
from flagprof.telemetry.contract import ReadError
from flagprof.telemetry.nvml_compat import candidate_libraries, match_uuid, strip_prefix
from flagprof.vendors import adapter
from tests.telemetry.test_providers import Library


class DeviceLibrary(Library):
    """NVML enumerates physical devices independently of torch's logical order."""

    def __init__(self, *devices):
        self.devices = devices

    def nvmlDeviceGetCount_v2(self, count):
        count._obj.value = len(self.devices)
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, index, handle):
        handle._obj.value = index + 1
        return 0

    def nvmlDeviceGetUUID(self, handle, buffer, size):
        buffer.value = self.devices[handle.value - 1][0].encode()
        return 0

    def nvmlDeviceGetName(self, handle, buffer, size):
        buffer.value = self.devices[handle.value - 1][1].encode()
        return 0


def framework(uuid):
    properties = SimpleNamespace(uuid=uuid)
    return SimpleNamespace(cuda=SimpleNamespace(get_device_properties=lambda device: properties),
                           device=lambda device: SimpleNamespace(index=0))


class NvmlCompatTests(unittest.TestCase):
    def test_unconfirmed_registration_and_local_report_reference(self):
        for vendor in ('thead', 'kunlunxin'):
            with self.subTest(vendor=vendor), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                monitor = root/'monitor'/'run'
                monitor.mkdir(parents=True)
                atomic_json(monitor/'manifest.json', dict(status='complete'))
                atomic_json(monitor/'inventory.json', dict(status='complete', entities=[],
                            boot_id=proc_key()['boot_id'], started_raw_ns=0, ended_raw_ns=1))
                handle = object.__new__(Attachment)
                handle.monitor_enabled = True
                handle.monitor_reference = root/'monitor-ref.json'
                handle.monitor_parent = handle.target_device = None
                handle.state = dict(format_vendor=vendor)
                handle.device_lock = threading.RLock()
                handle.rank = 0
                bind(handle.monitor_reference, root=root, topology='local', monitor=monitor)
                with patch.object(handle, '_save'), patch.dict('sys.modules', torch=framework('GPU-b')), \
                     patch('ctypes.CDLL', side_effect=OSError('driver unavailable')):
                    handle.register_device('cuda:0')
                identity = handle.state['device_identity']
                self.assertEqual(identity['status'], 'unknown')
                self.assertTrue(identity['reason'])
                self.assertNotIn('entity', identity)
                reference, _, _ = resolve_reference(handle.monitor_reference)
                self.assertEqual(reference['devices'], [identity])
                self.assertEqual(reference['status'], 'partial')
                legacy = json.loads(handle.monitor_reference.read_text())
                legacy['devices'][0]['status'] = 'available'
                atomic_json(handle.monitor_reference, legacy)
                original = handle.monitor_reference.read_bytes()
                reference, _, _ = resolve_reference(handle.monitor_reference)
                self.assertEqual(reference['devices'], [identity])
                self.assertEqual(handle.monitor_reference.read_bytes(), original)

    def test_remapped_logical_device_requires_unique_framework_uuid(self):
        for vendor, model, prefix in (('thead', 'PPU-ZW810E', 'PPU'), ('kunlunxin', 'P800 OAM', 'P800')):
            execution = adapter(vendor, 'execution')
            lib = DeviceLibrary(('GPU-A', model), ('GPU-B', model))
            with self.subTest(vendor=vendor), patch('ctypes.CDLL', return_value=lib), \
                 patch.dict(os.environ, {'XPU_VISIBLE_DEVICES': '1', 'CUDA_VISIBLE_DEVICES': '1'}):
                with patch.dict('sys.modules', torch=framework(prefix+'-b')):
                    identity = execution.physical_identity('cuda:0')
                self.assertEqual((identity['entity'], identity['index']), ('chip:GPU-B', 1))
                for absent in (None, '', 'GPU-unmatched'):
                    with patch.dict('sys.modules', torch=framework(absent)):
                        unknown = execution.physical_identity('cuda:0')
                    self.assertEqual(unknown['status'], 'unknown')
                    self.assertNotIn('entity', unknown)
                lib.devices = [('GPU-A', model), (prefix+'-a', model)]
                with patch.dict('sys.modules', torch=framework('GPU-A')):
                    self.assertEqual(execution.physical_identity('cuda:0')['status'], 'unknown')
                with self.assertRaisesRegex(ReadError, 'ambiguous telemetry UUID'):
                    adapter(vendor, 'telemetry').Provider()

    def test_selected_devices_and_fallback_to_a_verified_library(self):
        vendor = adapter('kunlunxin', 'telemetry')
        mixed = DeviceLibrary(('GPU-A', 'NVIDIA A100'), ('GPU-B', 'P800 OAM'))
        with patch('ctypes.CDLL', return_value=mixed):
            with self.assertRaisesRegex(ReadError, 'NVIDIA A100'):
                vendor.Provider(devices='all')
            with self.assertRaisesRegex(ReadError, 'missing 9'):
                vendor.Provider(devices='1,9')
            selected = vendor.Provider(devices='GPU-B').inventory['entities']
            self.assertEqual([row['entity'] for row in selected], ['chip:GPU-B'])

        def library(path):
            if path == 'wrong.so':
                return DeviceLibrary(('GPU-B', 'NVIDIA A100'))
            if path == 'libxpunvidia-ml.so':
                return DeviceLibrary(('GPU-B', 'P800 OAM'))
            return SimpleNamespace()  # A loadable library lacking the NVML entry points.

        with patch('ctypes.CDLL', side_effect=library), \
             patch.dict(os.environ, FLAGPROF_TELEMETRY_LIBRARY='wrong.so'), \
             patch.dict('sys.modules', torch=framework('P800-B')):
            inventory = vendor.Provider().inventory
            identity = adapter('kunlunxin', 'execution').physical_identity('cuda:0')
            self.assertEqual(inventory['library'], 'libxpunvidia-ml.so')
            self.assertEqual((identity['library'], identity['entity']),
                             (inventory['library'], inventory['entities'][0]['entity']))

    def test_vendor_evidence_for_check_and_target(self):
        for vendor, model, other in (('thead', 'PPU-ZW810E', 'P800 OAM'),
                                     ('kunlunxin', 'P800 OAM', 'PPU-ZW810E')):
            for name, accepted in ((model, True), (other, False), ('NVIDIA A100', False), ('GPU', False)):
                with self.subTest(vendor=vendor, name=name), \
                     patch('ctypes.CDLL', return_value=DeviceLibrary(('GPU-A', name))), \
                     patch.dict('sys.modules', torch=framework('GPU-A')):
                    stream = io.StringIO()
                    with contextlib.redirect_stdout(stream):
                        code = check.run(vendor, 'all', True)
                    report = json.loads(stream.getvalue())
                    self.assertEqual((code, report['ok']), (0, True) if accepted else (2, False))
                    identity = adapter(vendor, 'execution').physical_identity('cuda:0')
                    if accepted:
                        self.assertEqual(report['entities'][0]['entity'], identity['entity'])
                    else:
                        self.assertIn(name, report['error'])
                        self.assertNotIn('entity', identity)

    def test_strip_prefix_variants(self):
        self.assertEqual(strip_prefix('GPU-abc'), 'abc')
        self.assertEqual(strip_prefix('PPU-abc'), 'abc')
        self.assertEqual(strip_prefix('P800-abc'), 'abc')
        self.assertEqual(strip_prefix('abc'), 'abc')
        self.assertEqual(strip_prefix(None), '')

    def test_match_uuid_is_body_based(self):
        candidates = ['GPU-011ef111-aaa', 'GPU-011ef111-bbb', None]
        self.assertEqual(match_uuid(candidates, 'PPU-011ef111-bbb'),
                         (1, 'GPU-011ef111-bbb'))
        self.assertEqual(match_uuid(candidates, '011ef111-aaa'),
                         (0, 'GPU-011ef111-aaa'))
        self.assertEqual(match_uuid(candidates, 'P800-011ef111-aaa'),
                         (0, 'GPU-011ef111-aaa'))

    def test_env_override_is_tried_first(self):
        with patch.dict(os.environ, dict(FLAGPROF_TELEMETRY_LIBRARY='/opt/vendor/libnvidia-ml.so')):
            candidates = candidate_libraries()
        self.assertEqual(candidates[0], '/opt/vendor/libnvidia-ml.so')

    def test_load_error_enumerates_every_attempt(self):
        with patch.dict(os.environ, dict(FLAGPROF_TELEMETRY_LIBRARY='/nope/lib.so')), \
             patch('ctypes.CDLL', side_effect=OSError('cannot open')):
            candidates = candidate_libraries()
            with self.assertRaises(ReadError) as caught:
                adapter('thead', 'telemetry').Provider()
        message = str(caught.exception)
        self.assertIn('tried ' + str(len(candidates)) + ' path(s)', message)
        for path in candidates:
            self.assertIn(path, message)

    def test_check_command_is_success_or_diagnosable(self):
        """`flagprof telemetry check` must either resolve the provider or
        report every attempted path plus an actionable hint."""
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            code = check.run('thead', 'all', True)
        output = stream.getvalue()
        self.assertIn(code, (0, 2), 'exit code must signal success or failure')
        if code == 0:
            self.assertIn('source', output)
            self.assertIn('library', output)
        else:
            self.assertIn('tried', output)
            self.assertIn('hint', output)

    def test_match_uuid_rejects_unknown_and_empty(self):
        candidates = ['GPU-011ef111-aaa']
        self.assertEqual(match_uuid(candidates, 'deadbeef'), (None, None))
        self.assertEqual(match_uuid(candidates, ''), (None, None))
        self.assertEqual(match_uuid(candidates, None), (None, None))
        self.assertEqual(match_uuid([None, None], 'anything'), (None, None))


if __name__ == '__main__':
    unittest.main()
