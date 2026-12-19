# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Exercise the real lease and cleanup code with an isolated Docker double."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from base.vendors.cambricon import recovery as rec

CID = 'a' * 64
OTHER = 'b' * 64
RUN = 'benchmark-123'
HOST = {'devices': [{'host_physical_id': 4, 'uuid': '1234-ABCD'}]}


class Docker:
    def __init__(self):
        self.actions = []
        self.fail = False
        self.hook = None
        self.rows = {}

    def run(self, argv, **kwargs):
        self.actions.append(argv)
        verb = argv[1]
        out = ''
        if verb == 'ps':
            out = '\n'.join(i for i in self.rows if 'id=' + i in argv or 'name=^/flagperf-' in argv)
        elif verb == 'inspect':
            out = json.dumps([self.rows[argv[-1]]])
        elif verb == 'logs':
            out = 'previous run logs'
        elif verb == 'stop':
            if self.hook:
                self.hook()
        elif verb == 'rm':
            if not self.fail:
                del self.rows[argv[-1]]
        else:
            raise AssertionError(argv)
        return {'stdout': out, 'returncode': int(self.fail and verb == 'rm'), 'stderr': ''}

    checked = run


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.docker = Docker()
        # A real exited launcher gives a process identity without a live scheduler.
        self.pid = subprocess.Popen([sys.executable, '-B', '-S', '-c', 'pass'])
        self.pid.wait(timeout=10)
        self.owner = rec._identity(HOST['devices'], self.pid.pid)
        self.row = {'Id': CID, 'Name': '/flagperf-' + RUN, 'Image': 'sha256:1234',
                    'Config': {'Labels': {'flagperf.run_id': RUN, rec.OWNER: json.dumps(self.owner)}},
                    'State': {'Status': 'running', 'Running': True},
                    'Mounts': [dict(Type='bind', Source=str(rec.PROJECT / 'base'),
                                    Destination='/workspace/FlagPerf/base')],
                    'HostConfig': {'Devices': [dict(PathOnHost='/dev/cambricon_dev4')]}}
        self.docker.rows[CID] = self.row
        self.spec = dict(root=self.root / 'locks', resource_keys=['cambricon/1234-ABCD'],
                         compatibility_paths=[self.root / 'compat.lock'])
        for name, result in [('lease_spec', self.spec), ('inspect_host', HOST)]:
            mock = patch.object(rec.CambriconProvider, name, return_value=result)
            setattr(self, name, mock.start())
            self.addCleanup(mock.stop)

    def recover(self, apply=True):
        return rec.recover(self.docker, self.root / 'journal', apply=apply)[0]['status']

    def test_exited_dead_created_and_running_orphans(self):
        for state in ('exited', 'dead', 'created', 'running'):
            with self.subTest(state=state):
                self.row['State'].update(Status=state, Running=state == 'running')
                self.docker.rows[CID] = self.row
                self.docker.actions.clear()
                self.assertEqual(self.recover(), 'recovered')
                self.assertNotIn(CID, self.docker.rows)
                self.assertEqual(any(a[1] == 'stop' for a in self.docker.actions), state == 'running')
                self.assertIn(['docker', 'rm', '-f', CID], self.docker.actions)
                self.assertIn('previous run logs', (self.root / 'journal' / CID / 'container-logs.json').read_text())
        self.assertEqual(self.inspect_host.call_count, 4)

    def test_historical_owned_run_without_new_label(self):
        del self.row['Config']['Labels'][rec.OWNER]
        self.row['Mounts'].append(dict(Type='bind', Source=str(self.root / 'control'),
                                       Destination='/run/flagperf'))
        rec.save(self.root / 'container-inspect.json', self.row)
        rec.save(self.root / 'control/host-context.json', dict(host=HOST, run_id=RUN))
        rec.save(self.root / 'lease.json', dict(pid=self.pid.pid, run_id=RUN,
                                                 resource_keys=self.spec['resource_keys']))
        self.assertEqual(self.recover(), 'recovered')

    def test_historical_operation_worker_without_new_label(self):
        del self.row['Config']['Labels'][rec.OWNER]
        self.row['Name'] = '/flagperf-op-' + RUN + '-device'
        root = self.root / 'operation' / 'result' / ('operation-' + RUN)
        self.row['Mounts'] = [dict(Type='bind', Source=str(root), Destination='/evidence'),
                              dict(Type='bind', Source=str(root / 'source'), Destination='/operation')]
        lease = dict(pid=self.pid.pid, run_id=RUN, resource_keys=self.spec['resource_keys'])
        rec.save(root / 'summary.json', dict(vendor='cambricon', run_id=RUN, lease=lease,
                                        actual_image_id=self.row['Image'], preflight=HOST))
        with patch.object(rec, 'PROJECT', self.root):
            self.assertEqual(self.recover(), 'recovered')
        self.assertFalse(self.docker.rows)

    def test_inspection_failure_blocks_until_absence_confirmed(self):
        with patch.object(rec, '_inspect', side_effect=RuntimeError('Docker timed out')):
            self.assertEqual(self.recover(), 'recovery-required')
        self.assertIn(CID, self.docker.rows)
        self.assertFalse(any(a[1] in ('stop', 'rm') for a in self.docker.actions))

    def test_worker_removed_between_listing_and_inspection(self):
        def disappeared(commands, cid):
            del commands.rows[cid]
            raise RuntimeError('no such container')
        with patch.object(rec, '_inspect', side_effect=disappeared):
            self.assertEqual(self.recover(), 'skipped')
        self.assertFalse(any(a[1] in ('stop', 'rm') for a in self.docker.actions))

    def test_living_owner_unknown_foreign_and_invalid_records_protected(self):
        labels = self.row['Config']['Labels']
        for change in (dict(pid=os.getpid()), dict(uid=rec._uid()+1), dict(project='/other'),
                       dict(cards=[[3, '1234-ABCD']]), dict(cards=[[4, '../invalid']])):
            labels[rec.OWNER] = json.dumps(dict(self.owner, **change))
            self.assertEqual(self.recover(), 'skipped')
        del labels[rec.OWNER]
        self.assertEqual(self.recover(), 'skipped')
        labels.clear()
        self.assertEqual(self.recover(), 'skipped')
        self.assertFalse(any(a[1] in ('stop', 'rm') for a in self.docker.actions))

    def test_dry_run_and_existing_lease(self):
        self.assertEqual(self.recover(False), 'candidate')
        self.assertFalse((self.root / 'compat.lock').exists())
        with rec.DeviceLease([], run_id='active', kind='operation', **self.spec):
            self.assertEqual(self.recover(), 'skipped')
            self.assertIn(CID, self.docker.rows)
            inode = (self.root / 'compat.lock').stat().st_ino
        self.assertEqual(self.recover(), 'recovered')
        self.assertEqual((self.root / 'compat.lock').stat().st_ino, inode)

    def test_concurrent_reclaimer_cannot_interfere(self):
        other = []
        self.docker.hook = lambda: other.append(self.recover())
        self.assertEqual(self.recover(), 'recovered')
        self.assertEqual(other, ['skipped'])
        self.assertEqual(sum(a[1] == 'rm' for a in self.docker.actions), 1)

    def test_replacement_with_same_name_is_never_removed(self):
        def replace():
            self.row['Id'] = OTHER
            return self.spec
        self.lease_spec.side_effect = lambda host: replace()
        self.assertEqual(self.recover(), 'recovery-required')
        self.assertFalse(any(a[1] in ('stop', 'rm') for a in self.docker.actions))

    def test_failure_records_evidence_and_releases_locks(self):
        self.docker.fail = True
        self.assertEqual(self.recover(), 'recovery-required')
        result = json.loads((self.root / 'journal' / CID / 'cleanup.json').read_text())
        self.assertFalse(result['container_absent'])
        with rec.DeviceLease([], run_id='retry', kind='operation', **self.spec):
            self.assertIn(CID, self.docker.rows)

    def test_postflight_identity_drift_blocks_retry(self):
        self.inspect_host.return_value = dict(devices=[dict(host_physical_id=4, uuid='changed')])
        self.assertEqual(self.recover(), 'recovery-required')

    def test_operation_workers_share_one_lease_and_postflight(self):
        self.row['Name'] = '/flagperf-op-' + RUN + '-device'
        self.row['Mounts'] = [dict(Type='bind', Source='/results', Destination='/evidence'),
                              dict(Type='bind', Source='/results/source', Destination='/operation')]
        self.docker.rows[OTHER] = dict(self.row, Name='/flagperf-op-' + RUN + '-cpu',
                                       Id=OTHER, HostConfig=dict(Devices=[]))
        self.assertEqual(self.recover(), 'recovered')
        self.assertEqual(self.docker.rows, {})
        self.inspect_host.assert_called_once()

    def test_scripts_never_delete_shared_locks_or_containers(self):
        for script in (rec.PROJECT / 'docs/cambricon').glob('*.sh'):
            subprocess.run(['bash', '-n', str(script)], check=True)
            self.assertNotIn('docker rm', script.read_text())
            self.assertNotRegex(script.read_text(), r'\brm\b.*\.lock')


if __name__ == '__main__':
    unittest.main()
