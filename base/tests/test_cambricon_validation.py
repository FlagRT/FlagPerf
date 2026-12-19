# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Exercise the standalone device guard and validation drivers without Docker or sudo."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from base.executors.common import DeviceLeaseError, runtime_lock_record
from base.vendors.cambricon import validation as guard


class GuardTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.spec = dict(root=self.root / 'locks', resource_keys=['cambricon/MLU4'],
                         compatibility_paths=[self.root / 'old.lock'])
        self.args = SimpleNamespace(cards=[4], shared=False, command='test-probe', allow_candidate_runtime=True,
                                    models=None, targets=None, training_output=None, record_output=None)
        self.commands = Mock()
        image = runtime_lock_record(vendor='cambricon')['image_manifest']['image_id']
        self.commands.checked.return_value = dict(stdout=json.dumps([dict(Id=image, Architecture='amd64')]))
        self.host = dict(devices=[dict(host_physical_id=4, uuid='MLU4', pci_bdf='pci', device_major=508,
                                       device_minor=4, host_device_node='dev4', container_node='dev4')])
        for attr, value in [('inspect_host', self.host), ('lease_spec', self.spec)]:
            mock = patch.object(guard.CambriconProvider, attr, return_value=value)
            setattr(self, attr, mock.start())
            self.addCleanup(mock.stop)
        mock = patch.object(guard, 'ManagedContainer')
        self.container = mock.start().return_value
        self.addCleanup(mock.stop)
        self.container.cleanup.return_value = dict(container_absent=True)
        self.container.wait.return_value = 0
        guard.save(self.root / 'container-logs.json', dict(returncode=0, stdout='', stderr=''))

    def execute(self):
        return guard.execute(self.args, self.root, self.commands)

    def test_exclusive_preflight_both_before_and_after_lease(self):
        for count in (0, 1):
            self.inspect_host.side_effect = [self.host]*count + [RuntimeError('occupied')]
            with self.assertRaisesRegex(RuntimeError, 'occupied'):
                self.execute()
            self.container.start.assert_not_called()
            self.assertFalse(self.inspect_host.call_args.kwargs['allow_shared'])

    def test_shared_opt_in_does_not_override_live_lease(self):
        self.args.shared = True
        with guard.DeviceLease([], run_id='active', kind='benchmark', **self.spec):
            with self.assertRaises(DeviceLeaseError):
                self.execute()
        self.container.create.assert_not_called()

    def test_bound_nodes_owner_and_lease_through_postflight(self):
        self.args.shared = True

        def inspect(*args, **kwargs):
            self.assertTrue(kwargs['allow_shared'])
            if args[3].name != 'preflight':
                with self.assertRaises(DeviceLeaseError), guard.DeviceLease([], run_id='other', kind='test', **self.spec):
                    pass
            return self.host

        self.inspect_host.side_effect = inspect
        self.assertEqual(self.execute(), 0)
        self.assertEqual(self.inspect_host.call_count, 3)
        options, expected = self.container.create.call_args.args
        self.assertIn('flagperf.cambricon.owner=', ' '.join(options))
        self.assertEqual({d[0] for d in expected['devices']}, {'/dev/cambricon_dev4', *guard.REQUIRED_DEVICES})
        self.assertIn((str(guard.PROJECT / 'base'), '/workspace/FlagPerf/base', False), expected['mounts'])
        with guard.DeviceLease([], run_id='later', kind='test', **self.spec):
            pass

    def test_timeout_preserves_cleanup_and_postflight(self):
        self.container.wait.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            self.execute()
        self.container.cleanup.assert_called_once()
        self.assertEqual(self.inspect_host.call_count, 3)

    def test_failed_command_or_unknown_cleanup_is_fatal(self):
        self.container.wait.return_value = 2
        self.assertEqual(self.execute(), 1)
        self.container.cleanup.return_value = dict(container_absent=None)
        with self.assertRaisesRegex(RuntimeError, 'cleanup'):
            self.execute()


class DriverTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / 'base').mkdir()
        self.docs = self.root / 'docs/cambricon'
        self.docs.mkdir(parents=True)
        for source in (guard.PROJECT / 'docs/cambricon').glob('*.sh'):
            shutil.copyfile(source, self.docs / source.name)
        self.log = self.root / 'calls'
        self.env = dict(os.environ, PATH=str(self.root)+os.pathsep+os.environ['PATH'], CALLS=str(self.log),
                        SHARED='0', CARDS='4,5', STAGES='base,training,inference', RC='0', ROW='{"status":"passed"}')
        self.stub('sudo', r'''
echo "$*" >> "$CALLS"
case "$*" in
  *recovery.py*) exit 0 ;;
  *validation.py*) exit "${PROBE_RC:-0}" ;;
esac
while (( $# )); do
  case "$1" in
    --result-dir) out=$2; break ;;
    --result-root) out=$2/example; break ;;
  esac
  shift
done
mkdir -p "$out"
echo "$ROW" > "$out/summary.json"
mkdir "$out/toolkit-evidence"
echo '{"cases":{}}' > "$out/toolkit-evidence/manifest.json"
exit "$RC"
''')
        self.stub('cnmon', "echo 'Physical Memory'; echo 'Used: 0 MiB'")
        self.stub('sleep', 'exit 1')

    def stub(self, name, content):
        path = self.root / name
        path.write_text('#!/bin/bash\nset -eu\n' + content + '\n')
        path.chmod(0o700)

    def driver(self, script, *args):
        path = self.docs / (script + '.sh')
        if script != 'validation-batch':
            for var, value in [('ROOT', self.root), ('OUT', self.root / script), ('LOG', self.root / 'log')]:
                path.write_text(re.sub('^' + var + '=.*$', var+'='+str(value), path.read_text(), flags=re.M))
        return subprocess.run(['bash', str(path), *args], env=self.env, timeout=10, capture_output=True, text=True)

    def test_hard_failure_stops_following_probes_and_keeps_recovery(self):
        self.env.update(RC='1', ROW='{"status":"failed","failure_stage":"host-preflight","error":"is occupied"}')
        result = self.driver('validation-batch')
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertNotIn('validation.py', self.log.read_text())
        self.assertEqual(self.log.read_text().count('recovery.py'), 2)

    def test_partial_is_preserved_through_successful_probes(self):
        self.env.update(RC='2', ROW='{"status":"partial"}')
        result = self.driver('validation-batch', '--shared')
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.log.read_text().count('--cards 4 --shared'), 2)

    def test_probe_only_mode_and_bad_selection(self):
        for cards in ('4,4', '8', '0,1,'):
            self.assertNotEqual(self.driver('validation-batch', '--cards', cards).returncode, 0)
        self.assertFalse(self.log.exists())
        self.env.update(PROBE_RC='1')
        result = self.driver('validation-batch', '--stages', 'training,inference')
        self.assertEqual(result.returncode, 1)
        self.assertEqual(self.log.read_text().count('validation.py'), 1)
        self.assertNotIn('--shared', self.log.read_text())

    def test_retry_entry_preserves_partial_and_rejects_false_success(self):
        self.env.update(RC='2', ROW='{"status":"partial"}')
        self.assertEqual(self.driver('comm8-p2p-retry', '5,4').returncode, 2)
        self.env.update(RC='1', ROW='{"status":"passed","report_error":"write error"}')
        result = self.driver('validation-batch')
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertNotIn('validation.py', self.log.read_text())

    def test_retry_does_not_mask_report_failure(self):
        self.env.update(RC='1', ROW='{"status":"passed","report_error":"write error"}')
        self.assertEqual(self.driver('comm8-p2p-retry', '5,4').returncode, 1)
        self.assertEqual(self.log.read_text().count('benchmark run'), 1)

    def test_eight_card_exit_code_survives_summary_printing(self):
        self.env.update(RC='2', ROW='{"status":"partial"}')
        self.assertEqual(self.driver('p2p-8card-full').returncode, 2)
