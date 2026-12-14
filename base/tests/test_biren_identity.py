"""BR166 identity joins across host selection, SUPA, brml and inference telemetry."""
import ctypes
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'base'), str(ROOT / 'inference')]

from base.vendors.biren.provider import binding_records
from toolkits._common.biren.BR166 import contract


def card(physical, mounted, uuid, pci):
    node = f'/dev/biren/card_{physical}'
    return dict(host_physical_id=physical, local_index=mounted, uuid=uuid,
                pci_bdf=pci, host_device_node=node, container_node=node, device_minor=physical)


A = card(2, 0, 'AP0H4308011', '00000000:05:00.0')
B = card(6, 1, 'RX000312074', '00000000:63:00.0')
SLOTS = [A, B]
UUIDS = [A['uuid'], B['uuid']]
PCIS = [A['pci_bdf'], B['pci_bdf']]


class BirenIdentityTests(unittest.TestCase):
    def test_request_order_is_not_driver_order(self):
        point = dict(mode='uni-read', source=6, destination=2)
        bindings = contract.verify_point_identity(point, [B, A], SLOTS, PCIS, UUIDS)
        self.assertEqual([b['runtime_ordinal'] for b in bindings], [1, 0])
        self.assertEqual([b['host_physical_id'] for b in bindings], [6, 2])
        host = binding_records([B, A], [u.lower().encode() for u in UUIDS])
        self.assertEqual([b['framework_logical_id'] for b in host], [1, 0])

    def test_reject_ambiguous_drifted_or_invisible_endpoints(self):
        point = dict(mode='capacity-query', source=6)
        for slots, visible, pcis, uuids in (
            (SLOTS, [A], PCIS[:1], UUIDS),
            (SLOTS, [A, A], PCIS, UUIDS),
            (SLOTS, [A, dict(B, uuid='wrong')], PCIS, UUIDS),
            (SLOTS, [B, A], PCIS, UUIDS),
            (SLOTS, SLOTS, PCIS, UUIDS[::-1]),
            ([A, dict(B, uuid=A['uuid'].lower())], SLOTS, PCIS, UUIDS),
            ([A, dict(B, pci_bdf=A['pci_bdf'])], SLOTS, PCIS, UUIDS),
            ([A, dict(B, local_index=0)], SLOTS, PCIS, UUIDS),
        ):
            with self.subTest(visible=visible, uuids=uuids), self.assertRaises(ValueError):
                contract.verify_point_identity(point, slots, visible, pcis, uuids)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Toolkit uses Linux runtime bindings')
    def test_capacity_queries_the_mounted_index_and_parent_rechecks_identity(self):
        from toolkits._common.biren.BR166 import measure_child as child
        point = dict(mode='capacity-query', source=6)
        spec = dict(point=point, slots=SLOTS, visible_slots=[B], repetition=1, repeat_count=1)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ), \
                patch.object(child, 'SupaRuntime') as runtime, patch.object(child, 'BrmlIdentity') as brml:
            runtime.return_value.device_count.return_value = 1
            runtime.return_value.pci_bus_id.return_value = B['pci_bdf']
            brml.return_value.uuids.return_value = UUIDS
            brml.return_value.memory_info_mib.return_value = dict(total_memory_mib=4096)
            path, output = Path(tmp) / 'spec.json', Path(tmp) / 'out.json'
            path.write_text(json.dumps(spec))
            self.assertEqual(child.main(['--spec', str(path), '--output', str(output)]), 0)
            brml.return_value.memory_info_mib.assert_called_once_with(1)
            self.assertEqual(os.environ['SUPA_VISIBLE_DEVICES'], '1')
            record = json.loads(output.read_text())
        contract.validate_sample_record(record, point, 1, slots=SLOTS, visible_slots=[B])
        self.assertEqual(record['identity']['bindings'][0]['runtime_ordinal'], 0)
        for override in ({'uuid_matches': False}, {'bindings': []}, {'observed_pci': PCIS},
                         {'observed_uuids': UUIDS[::-1]}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                bad = dict(record, identity=dict(record['identity'], **override))
                contract.validate_sample_record(bad, point, 1, slots=SLOTS, visible_slots=[B])

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Toolkit uses Linux runtime bindings')
    def test_library_is_created_after_binding_the_requested_device(self):
        from toolkits._common.biren.BR166 import measure_child as child
        point = dict(mode='gemm', source=6)
        spec = dict(point=point, slots=SLOTS, visible_slots=SLOTS, repetition=1)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ), \
                patch.object(child, 'SupaRuntime') as rt, patch.object(child, 'BrmlIdentity') as brml, \
                patch.object(child, 'Sublas') as blas, patch.object(child, 'run_gemm', return_value={}) as gemm:
            rt.return_value.device_count.return_value = 2
            rt.return_value.pci_bus_id.side_effect = PCIS
            brml.return_value.uuids.return_value = UUIDS
            blas.return_value.create.side_effect = lambda: rt.return_value.rt.suSetDevice.assert_called_with(1)
            path = Path(tmp) / 'spec.json'
            path.write_text(json.dumps(spec))
            self.assertEqual(child.main(['--spec', str(path), '--output', str(Path(tmp) / 'out')]), 0)
            self.assertEqual(gemm.call_args.args[5][0]['local_index'], 1)

    def test_sampler_target_and_toolkit_agree_after_remapping(self):
        from flagprof.vendors.biren import telemetry
        csv = ''.join(f"{d['host_physical_id']},{d['uuid'].lower()},Biren166M,"
                      f"{d['pci_bdf'][4:]},1.12.0,65024,64,0,40,118\n" for d in SLOTS)
        brml = SimpleNamespace(brmlInit=Mock(), brmlDeviceGetCount=lambda: ctypes.c_uint(2),
                               brmlDeviceGetHandleByIndex=lambda i: i,
                               brmlDeviceGetUUID=lambda i: UUIDS[i].encode())
        for mask, visible in [('1,0', [B, A]), ('1', [B]), ('0,1', SLOTS)]:
            with self.subTest(mask=mask), patch.dict(os.environ, {'SUPA_VISIBLE_DEVICES': mask}), \
                    patch.dict(sys.modules, {'pybrml': brml}), \
                    patch.object(telemetry, '_brsmi_path', return_value='brsmi'), \
                    patch.object(telemetry.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout=csv)):
                binding, = contract.verify_point_identity(dict(source=6), SLOTS, visible,
                                                          [s['pci_bdf'] for s in visible], UUIDS)
                target = telemetry.STACK.physical_identity('supa:' + str(binding['runtime_ordinal']))
                sample = telemetry.Provider(devices='6').calls()[0].read()
                self.assertEqual(sample.entity, binding['entity'])
                self.assertEqual(target['index'], binding['host_physical_id'])
                for key in ('entity', 'uuid', 'pci_bdf', 'runtime_ordinal', 'mounted_index'):
                    self.assertEqual(target[key], binding[key])
