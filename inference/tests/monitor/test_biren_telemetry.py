# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Device-free checks through the same CLI, registry and read calls as the agent."""
from contextlib import redirect_stdout
import ctypes
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from flagprof import cli
from flagprof.registry import Registry
from flagprof.telemetry.contract import Call, Observation, ReadError
from flagprof.vendors.biren import execution, telemetry


A = '0,AP0H4308011,Biren166M,00000000:05:00.0,1.12.0,65024,64,0,40,118\n'
B = '2,RX000312074,Biren166M,00000000:63:00.0,1.12.0,65024,640,3,34,119\n'


def output(csv):
    return subprocess.CompletedProcess([], 0, csv, '')


class BrsmiTests(unittest.TestCase):
    def setUp(self):
        path = patch.object(telemetry, '_brsmi_path', return_value='brsmi')
        run = patch.object(telemetry.subprocess, 'run', return_value=output(A + B))
        self.path = path.start()
        self.addCleanup(path.stop)
        self.run = run.start()
        self.addCleanup(run.stop)

    def provider(self, devices='all'):
        return Registry().create('telemetry.biren', devices=devices)[0]

    def test_registry_returns_lazy_calls_with_consistent_entities_and_units(self):
        provider = self.provider('2,0')
        self.assertEqual(self.run.call_count, 1)
        calls = provider.calls()
        self.assertEqual([c.entity for c in calls], ['chip:RX000312074', 'chip:AP0H4308011'])
        self.assertEqual([e['entity'] for e in provider.inventory['entities']], [c.entity for c in calls])
        self.assertIsInstance(calls[0], Call)
        self.run.return_value = output(B.replace(',640,3,', ',642,42,'))
        observed = calls[0].read()
        self.assertIsInstance(observed, Observation)
        self.assertEqual(self.run.call_args.args[0][-2:], ['-i', '2'])
        self.assertEqual(observed.entity, calls[0].entity)
        self.assertEqual(observed.values['memory.used'], 642 * 2**20)
        self.assertEqual(observed.values['biren.gpu.activity'], 42)
        self.assertFalse(observed.miss)

    def test_explicit_source_in_watch_configuration(self):
        from flagprof.monitor.session import configuration
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'watch.json'
            path.write_text(json.dumps({'source': 'brsmi'}))
            config = configuration(path)
        provider, _ = Registry().create('telemetry.biren', devices='all', source=config['source'], processes=True)
        self.assertEqual(len(provider.calls()), 2)

    def test_check_cli_reports_filtered_inventory(self):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(['telemetry', 'check', '--vendor', 'biren',
                                       '--devices', '2', '--json']), 0)
        report = json.loads(out.getvalue())
        self.assertEqual([e['entity'] for e in report['entities']], ['chip:RX000312074'])
        self.assertEqual(report['driver_version'], '1.12.0')

    def test_malformed_or_ambiguous_inventory_fails_closed(self):
        for csv in (A + A, A + B.replace('RX000312074', 'AP0H4308011'),
                    A + B.replace('63:00.0', '05:00.0'), A.replace('05:00.0', 'bad'),
                    A.replace('Biren166M', 'unknown'), '0,wrong\n', ''):
            self.run.return_value = output(csv)
            with self.subTest(csv=csv), self.assertRaises(ReadError):
                self.provider()
        self.run.return_value = output(A)
        for choice in ('1', '0,0', '0,1', ''):
            with self.subTest(choice=choice), self.assertRaises(ReadError):
                self.provider(choice)

    def test_missing_activity_retains_other_values_and_reports_reason(self):
        call = self.provider([2]).calls()[0]
        self.run.return_value = output(B.replace(',3,34,', ',N/A,nan,'))
        obs = call.read()
        self.assertEqual(obs.miss, {'biren.gpu.activity': 'unsupported', 'temperature.chip': 'invalid'})
        self.assertEqual(obs.values['power.draw'], 119)
        self.assertIsNone(obs.values['biren.gpu.activity'])

    def test_changed_identity_or_timeout_does_not_reuse_old_telemetry(self):
        call = self.provider('2').calls()[0]
        self.run.return_value = output(B.replace('RX000312074', 'RX000312075'))
        self.assertEqual(set(call.read().miss.values()), {'read_error'})
        self.run.side_effect = subprocess.TimeoutExpired('brsmi', 2)
        self.assertEqual(set(call.read().miss.values()), {'timeout'})

    def test_ambiguous_masks_never_guess_a_physical_card(self):
        brml = SimpleNamespace(brmlInit=Mock(), brmlDeviceGetCount=lambda: 2,
                               brmlDeviceGetHandleByIndex=lambda i: i,
                               brmlDeviceGetUUID=lambda i: ('AP0H4308011', 'RX000312074')[i])
        for mask in ('', '1,1', '-1', '0,2', '0,,1', '0,+1'):
            with self.subTest(mask=mask), patch.dict(sys.modules, {'pybrml': brml}), \
                    patch.dict(os.environ, {'SUPA_VISIBLE_DEVICES': mask}):
                self.assertEqual(execution.physical_identity('supa:0')['status'], 'unknown')
        self.run.assert_not_called()

    def test_logical_target_is_joined_by_uuid_and_never_falls_back_on_mismatch(self):
        brml = SimpleNamespace(brmlInit=Mock(), brmlShutdown=Mock(),
                               brmlDeviceGetCount=lambda: ctypes.c_uint(2),
                               brmlDeviceGetHandleByIndex=lambda i: i,
                               brmlDeviceGetUUID=lambda i: (b'AP0H4308011', b'RX000312074')[i])
        with patch.dict(sys.modules, {'pybrml': brml}), patch.dict(os.environ, {'SUPA_VISIBLE_DEVICES': '1,0'}):
            self.assertEqual(execution.physical_identity('supa:0')['entity'], 'chip:RX000312074')
            self.run.return_value = output(A)
            self.assertEqual(execution.physical_identity('supa:0')['status'], 'unknown')
            self.path.side_effect = ReadError('unsupported')
            device = SimpleNamespace(type='supa', index=1)
            self.assertEqual(execution.physical_identity(device)['entity'], 'chip:AP0H4308011')
            self.assertEqual(execution.physical_identity('supa:2')['status'], 'unknown')
            self.assertEqual(brml.brmlShutdown.call_count, 4)
