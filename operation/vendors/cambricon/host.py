# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Cambricon host identity and Base-compatible physical resource leases."""
import copy
import importlib
import os
import json
from pathlib import Path
import socket
import signal
import sys
import time


def base_modules():
    repository = Path(__file__).resolve().parents[3]
    for path in (repository, repository / 'base'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return (importlib.import_module('base.executors.common'),
            importlib.import_module('base.executors.lifecycle'),
            importlib.import_module('base.vendors.cambricon.provider'))


def check_process_visibility(proc=Path('/proc')):
    mounts = [line.split() for line in (proc / 'mounts').read_text().splitlines()]
    options = [row[3].split(',') for row in mounts if len(row) >= 4 and row[1] == '/proc' and row[2] == 'proc']
    if len(options) != 1 or any(o.startswith('hidepid=') and o not in ('hidepid=0', 'hidepid=off') for o in options[0]):
        raise RuntimeError('Cambricon host process visibility is incomplete')
    count = 0
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fd = os.open(entry / 'fd', os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        except FileNotFoundError:
            if not entry.exists():
                continue
            raise RuntimeError('Cambricon host process handles unavailable: ' + entry.name)
        except PermissionError as exc:
            raise RuntimeError('cannot inspect all host process handles; use an authorized account with full /proc access') from exc
        else:
            os.close(fd)
            count += 1
    return {'method': 'visible /proc inventory and readable fd directories', 'inspected_processes': count}


class HostSession:
    def __init__(self, root, devices, run_id, profile, allow_shared=False):
        self.common, lifecycle, vendor = base_modules()
        self.provider = vendor.CambriconProvider()
        self.commands = lifecycle.HostCommands()
        self.root, self.devices, self.run_id, self.profile = Path(root), list(devices), run_id, profile
        self.initial = None
        self.current = None
        self.lease = None
        self.allow_shared = bool(allow_shared)

    def observe(self, label):
        if os.environ.get('CAMBRICON_ALLOW_FOREIGN_OCCUPANCY') == '1':
            raise RuntimeError('Cambricon Operation does not accept CAMBRICON_ALLOW_FOREIGN_OCCUPANCY=1; '
                               'use --allow-shared-device for an explicit shared window')
        visibility = check_process_visibility()
        result = self.provider.inspect_host(
            {'expected_device_ids': self.profile['expected_device_ids']},
            self.devices, self.commands, self.root / 'host' / label, allow_shared=self.allow_shared)
        if self.allow_shared:
            result['shared_authorization'] = {
                'foreign_occupancy_observed': result['foreign_occupancy_observed'],
                'holders_recorded': result['holders'],
                'qualification': 'shared-authorized; exclusivity not established',
            }
        if [d['host_physical_id'] for d in result['devices']] != self.devices:
            raise RuntimeError('Cambricon observation differs from requested physical device order')
        result.update(host=socket.gethostname(), execution_context='host', process_visibility=visibility,
                      sharing_policy='shared-authorized' if self.allow_shared else 'exclusive-required',
                      performance_qualification='partial-shared-host' if self.allow_shared else 'exclusive-host-required')
        self.common.write_json(self.root / 'host' / (label + '-record.json'), result)
        return result

    def prepare_lease(self):
        self.initial = self.observe('prelease')
        self.lease = self.common.DeviceLease([], root=self.common.DEFAULT_LEASE_ROOT,
                                             run_id=self.run_id, kind='operation',
                                             **self.provider.lease_spec(self.initial))
        return self.lease

    def preflight(self, label='preflight'):
        if self.lease is None or not self.lease._streams or self.lease.acquired_at is None:
            raise RuntimeError('Cambricon preflight requires an acquired physical lease')
        current = self.observe(label)
        self.provider.check_identity(self.initial, current)
        self.current = current
        return current

    def recovery_labels(self):
        from base.vendors.cambricon.recovery import labels
        if self.current is None:
            raise RuntimeError('Cambricon recovery requires locked host observation')
        return labels(self.current)

    def binding(self, device):
        if self.current is None:
            raise RuntimeError('Cambricon host session is not locked')
        rows = [d for d in self.current['devices'] if d['host_physical_id'] == device]
        if len(rows) != 1:
            raise ValueError('selected Cambricon device is absent from locked observation')
        return copy.deepcopy(rows[0])


def cleanup_worker(worker, run_id):
    _, lifecycle, _ = base_modules()
    container = lifecycle.ManagedContainer(lifecycle.HostCommands(), worker['control'], worker['name'], run_id)
    # A docker run client can fail after the daemon has created the container.
    # Recover by exact name and check its ownership label before any deletion.
    container.create_attempted = True
    result = container.cleanup()
    if result.get('container_absent') is False and container.cid:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            observed = container.commands.run(
                ['docker', 'ps', '-a', '--no-trunc', '--filter', 'id=' + container.cid,
                 '--format', '{{.ID}}'], privileged=True, timeout=min(1, remaining))
            result['commands'].append(observed)
            if observed['returncode'] == 0 and not observed['stdout'].strip():
                result.update(container_absent=True, status='passed')
                break
            time.sleep(min(0.1, max(0, deadline - time.monotonic())))
        lifecycle.save(worker['control'] / 'cleanup.json', result)
    return result


def cleanup_process(proc, timeout=5):
    """Clean the session created by start_new_session, including surviving children."""
    reaped_children = []
    def exists():
        proc.poll()
        while True:
            try:
                child, status = os.waitpid(-proc.pid, os.WNOHANG)
            except ChildProcessError:
                break
            if child == 0:
                break
            if child == proc.pid:
                # os.waitstatus_to_exitcode is py3.9+; the declared host is
                # py3.8.10, so decode the wait status here (same semantics:
                # exit code, or -signum for a signal death).
                if os.WIFEXITED(status):
                    proc.returncode = os.WEXITSTATUS(status)
                elif os.WIFSIGNALED(status):
                    proc.returncode = -os.WTERMSIG(status)
                else:
                    raise RuntimeError('child %d reported a non-terminal wait status' % child)
            else:
                reaped_children.append(child)
        try:
            os.killpg(proc.pid, 0)
            return True
        except ProcessLookupError:
            return False
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if not exists():
            break
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + timeout
        while exists() and time.monotonic() < deadline:
            time.sleep(0.05)
    absent = not exists()
    if absent:
        proc.wait(timeout=timeout)
    return {'process_group': proc.pid, 'process_group_absent': absent,
            'reaped_children': reaped_children,
            'status': 'passed' if absent else 'failed'}
