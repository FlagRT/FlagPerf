# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Recover abandoned Cambricon validation containers, including prior runs."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[3]
if __name__ == '__main__':
    sys.path.insert(0, str(PROJECT))

from base.executors.common import DeviceLease, DeviceLeaseError
from base.executors.lifecycle import HostCommands, ManagedContainer, save
from base.vendors.cambricon.provider import CambriconProvider, card_node

OWNER = 'flagperf.cambricon.owner'


def _uid():
    # Validation scripts use sudo both for launching and for recovery.
    return int(os.environ.get('SUDO_UID', '0')) if os.getuid() == 0 else os.getuid()


def _identity(devices, pid):
    return dict(project=str(PROJECT), uid=_uid(), pid=pid,
                cards=[[d['host_physical_id'], d['uuid']] for d in devices])


def labels(host):
    """Record the scheduler, not the short-lived docker client or PID 1."""
    owner = _identity(host['devices'], os.getpid())
    return ['--label', OWNER + '=' + json.dumps(owner, separators=(',', ':'))]


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _legacy_owner(record, run_id):
    """Pre-label Base runs have a host-only lease and a saved Docker inspect."""
    mounts = {m['Destination']: Path(m['Source']) for m in record['Mounts'] if m['Type'] == 'bind'}
    operation = record['Name'].startswith('/flagperf-op-')
    if operation:
        root = mounts['/evidence']
        _require(root.parent == PROJECT / 'operation/result' and
                 mounts.get('/operation') == root / 'source', 'no matching Operation project')
    else:
        _require(mounts.get('/workspace/FlagPerf/base') == PROJECT / 'base',
                 'no matching project mount and owner label')
        control = mounts['/run/flagperf']
        _require(control.name == 'control', 'invalid control mount')
        root = control.parent
    _require(root.is_absolute() and root.resolve() == root
             and root.stat().st_uid == _uid(), 'historical run owner unknown')

    def read(relative):
        path = root / relative
        _require(path.resolve() == path and path.is_file() and path.stat().st_uid == _uid(),
                 'historical evidence not owned by caller')
        return json.loads(path.read_text(encoding='utf-8'))

    if operation:
        summary = read('summary.json')
        _require(summary['vendor'] == 'cambricon' and summary['run_id'] == run_id
                 and summary['actual_image_id'] == record['Image'], 'historical worker mismatch')
        lease = summary['lease']
        devices = summary['preflight']['devices']
    else:
        original = read('container-inspect.json')
        context = read('control/host-context.json')
        lease = read('lease.json')
        _require(original['Id'] == record['Id'] and original['Image'] == record['Image']
                 and context['run_id'] == run_id, 'historical container identity mismatch')
        devices = context['host']['devices']
    _require(lease['run_id'] == run_id, 'historical run mismatch')
    _require(sorted(lease['resource_keys']) == sorted('cambricon/' + d['uuid'] for d in devices),
             'historical lease mismatch')
    return _identity(devices, lease['pid'])


def _candidate(record, cid):
    _require(record['Id'] == cid and record['Name'].startswith('/flagperf-'), 'container changed')
    tags = record['Config'].get('Labels') or {}
    run_id = tags.get('flagperf.run_id')
    _require(isinstance(run_id, str) and re.fullmatch(r'[a-zA-Z0-9_-]+', run_id)
             and run_id.lower() in record['Name'].lower(), 'missing or inconsistent run ID')
    owner = json.loads(tags[OWNER]) if OWNER in tags else _legacy_owner(record, run_id)
    _require(owner['project'] == str(PROJECT) and owner['uid'] == _uid(), 'different project or user')
    _require(record['State']['Status'] in ('running', 'exited', 'dead', 'created'), 'transitional state')
    mounts = {m['Destination']: Path(m['Source']) for m in record['Mounts'] if m['Type'] == 'bind'}
    if record['Name'].startswith('/flagperf-op-'):
        _require(mounts.get('/operation') == mounts['/evidence'] / 'source', 'worker mount mismatch')
    else:
        _require(mounts.get('/workspace/FlagPerf/base') == PROJECT / 'base', 'project mount mismatch')
    pid = owner['pid']
    _require(type(pid) is int and 0 < pid < 2**31, 'invalid supervisor PID')
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        pass
    else:
        raise ValueError('supervisor still present')
    cards = owner['cards']
    _require(cards and all(type(i) is int and 0 <= i < 8 and
                           re.fullmatch(r'[A-Za-z0-9_-]{1,128}', uuid) for i, uuid in cards),
             'invalid device identity')
    _require(len({i for i, _ in cards}) == len({u for _, u in cards}) == len(cards),
             'ambiguous device assignment')
    mapped = {item['PathOnHost'] for item in record['HostConfig'].get('Devices') or []
              if item['PathOnHost'].startswith('/dev/cambricon_dev')}
    # Operation workers see one of the run's cards, or none in CPU phases.
    expected = {card_node(i) for i, _ in cards}
    _require(mapped <= expected if record['Name'].startswith('/flagperf-op-') else mapped == expected,
             'device mapping differs from lease')
    return run_id, pid, tuple(sorted((i, uuid) for i, uuid in cards))


def _inspect(commands, cid):
    rows = json.loads(commands.checked(['docker', 'inspect', '--type', 'container', cid],
                                       privileged=True)['stdout'])
    _require(isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], dict)
             and rows[0].get('Id') == cid, 'ambiguous container inspection')
    return rows[0]


def _postflight(provider, devices, commands, directory):
    ids = [d['host_physical_id'] for d in devices]
    observed = provider.inspect_host({'expected_device_ids': list(range(8))}, ids, commands,
                                     directory, allow_shared=False)
    if [(d['host_physical_id'], d['uuid']) for d in observed['devices']] != [
            (d['host_physical_id'], d['uuid']) for d in devices]:
        raise RuntimeError('device identity changed during recovery')


def recover(commands, directory, *, apply=False):
    """Only process an orphan while holding the same locks as the launcher."""
    provider = CambriconProvider()
    results = []
    groups = defaultdict(list)
    listing = commands.checked(['docker', 'ps', '-a', '--no-trunc', '--filter', 'name=^/flagperf-',
                                '--format', '{{.ID}}'], privileged=True)
    for cid in listing['stdout'].splitlines():
        if not re.fullmatch(r'[0-9a-f]{64}', cid):
            raise RuntimeError('invalid Docker container ID')
        try:
            record = _inspect(commands, cid)
        except (RuntimeError, ValueError, OSError) as exc:
            # A --rm worker may have exited after the listing. Only a confirmed
            # disappearance is harmless when Docker cannot supply the record.
            remaining = commands.checked(['docker', 'ps', '-a', '--no-trunc', '--filter', 'id=' + cid,
                                          '--format', '{{.ID}}'], privileged=True)
            status = 'recovery-required' if remaining['stdout'].strip() else 'skipped'
            results.append(dict(cid=cid, status=status, reason=str(exc)))
            continue
        try:
            key = _candidate(record, cid)
        except (ValueError, KeyError, TypeError, AttributeError, OSError, RuntimeError) as exc:
            results.append(dict(cid=cid, status='skipped', reason=str(exc)))
            continue
        groups[key].append((cid, record['Name'][1:]))

    for key, containers in groups.items():
        run_id, pid, cards = key
        devices = [dict(host_physical_id=i, uuid=uuid) for i, uuid in cards]
        entry = dict(run_id=run_id, pid=pid, cards=cards, cids=[c for c, _ in containers])
        results.append(entry)
        if not apply:
            entry.update(status='candidate')
            continue
        lease = DeviceLease([], run_id=run_id, kind='recovery',
                            **provider.lease_spec({'devices': devices}))
        try:
            with lease:
                for cid, name in containers:
                    current = _inspect(commands, cid)
                    if current['Name'] != '/' + name or _candidate(current, cid) != key:
                        raise RuntimeError('container identity changed while acquiring leases')
                    container = ManagedContainer(commands, directory / cid, name, run_id)
                    container.cid = cid
                    container.create_attempted = True
                    result = container.cleanup()
                    if result['container_absent'] is not True:
                        raise RuntimeError('container removal unconfirmed: ' + cid)
                _postflight(provider, devices, commands, directory / containers[0][0] / 'postflight')
                entry.update(status='recovered')
        except DeviceLeaseError as exc:
            entry.update(status='skipped', reason=str(exc))
        except (RuntimeError, ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
            entry.update(status='recovery-required', reason=str(exc))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='remove confirmed orphans under device leases')
    args = parser.parse_args()
    directory = Path(tempfile.mkdtemp(prefix='flagperf-cambricon-recovery-')) if args.apply else None
    try:
        results = recover(HostCommands(), directory, apply=args.apply)
    except (OSError, RuntimeError, ValueError) as exc:
        results = [dict(status='recovery-required', reason=str(exc))]
    if directory:
        if results:
            save(directory / 'recovery.json', results)
        else:
            directory.rmdir()
            directory = None
    print(json.dumps(dict(evidence=str(directory) if directory else None, results=results)))
    return int(any(row['status'] == 'recovery-required' for row in results))


if __name__ == '__main__':
    sys.exit(main())
