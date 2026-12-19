# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Strict Cambricon host inventory and occupancy checks; imports never query devices.

cnmon exposes no machine-readable CSV mode, so the inventory is one all-card
``cnmon info`` dump plus one all-card ``cnmon`` table dump (Bus-Id column),
joined by card index, plus one fresh ``info -c <index>`` query per selected
card, all parsed by the single grammar in cnmon.py.
"""
import json
import os
from pathlib import Path
import stat

from base.vendors.cambricon import runtime
from base.vendors.cambricon.cnmon import CNMON, machine_inventory, parse_info, validate_uuid
from base.vendors.cambricon.provider import (
    CONTROL_NODE, GDR_NODE, KNOWN_READONLY_MONITORS, authorized_monitors, card_node,
    validate_device_set, validate_pci_bdf,
)

# Cards on shared hosts may hold driver reserve or foreign allocations while
# otherwise idle; a live compute context exceeds this threshold (day-1 probe:
# a torch context plus a 1 GiB tensor measured ~320 MiB, allocator pages
# lazily, so the Biren 2048 MiB reserve is kept as the conservative gate).
IDLE_RESERVE_MIB = 2048
OCCUPANCY_SAMPLES = 3


def machine_info_arguments():
    return [CNMON, 'info']


def machine_table_arguments():
    return [CNMON]


def card_info_arguments(index):
    return [CNMON, 'info', '-c', str(index)]


def validate_health(record):
    if record.get('health_device') != 'Good':
        raise RuntimeError('card %d health state is %r, not Good' % (
            record['host_physical_id'], record.get('health_device')))
    if record.get('health_driver') != 'Running':
        raise RuntimeError('card %d driver health is %r, not Running' % (
            record['host_physical_id'], record.get('health_driver')))


def check_nodes(devices, control=CONTROL_NODE, gdr=GDR_NODE):
    for device in devices:
        info = Path(device['host_device_node']).lstat()
        if not stat.S_ISCHR(info.st_mode):
            raise RuntimeError('card node is not a character device: ' + device['host_device_node'])
        if os.minor(info.st_rdev) != device['host_physical_id']:
            raise RuntimeError('card node minor differs from the queried index')
        device['device_major'] = os.major(info.st_rdev)
        device['device_minor'] = os.minor(info.st_rdev)
    if not stat.S_ISCHR(Path(control).lstat().st_mode):
        raise RuntimeError('missing Cambricon control character device ' + control)
    if not stat.S_ISCHR(Path(gdr).lstat().st_mode):
        raise RuntimeError('missing Cambricon GDR character device ' + gdr)


def readonly_smi_arguments(arguments):
    """True for the read-only cnmon query forms; never for set/reset forms.

    The bare ``cnmon`` table and ``cnmon info [-c N] [-m|-u|-p|-e|-t|-f]``
    queries are read-only; anything carrying a mutation subcommand or a
    refresh loop is rejected so the caller fails closed.
    """
    lowered = [str(item).lower() for item in arguments]
    if not lowered:
        return True  # bare ``cnmon`` table dump
    if any(item in lowered for item in ('set', 'reset', 'unload', 'load', '-r', '--refresh')):
        return False
    return lowered[0] in ('info', '-c', '--card', '-e', '-m', '-u', '-p', '-t', '-f')


def inspect_handles(device, commands, directory, allow_observers=False, *, allow_shared=False):
    node = device['host_device_node']
    for attempt in range(3):
        handles = commands.run(['fuser', node], privileged=True,
                               evidence=directory / ('handles-%d-%d.json' % (device['host_physical_id'], attempt)))
        if handles['returncode'] == 1 and not handles['stdout'].strip() and not handles['stderr'].strip():
            return []
        pids = handles['stdout'].split()
        if (not (allow_observers or allow_shared) or handles['returncode'] != 0 or not pids or
                any(not pid.isascii() or not pid.isdecimal() or int(pid) <= 0 for pid in pids)
                or handles['stderr'].strip() != node + ':'):
            raise RuntimeError('device has open handles or handle check failed')
        if allow_shared:
            # fuser already identified the owners. Do not collect tenants' command lines.
            return [{'pid': int(pid), 'classification': 'shared-holder'} for pid in pids]
        observers = []
        vanished = False
        for pid in pids:
            prefix = directory / ('observer-%s-%d' % (pid, attempt))
            executable = commands.run(['readlink', '-e', '/proc/%s/exe' % pid], privileged=True,
                                      evidence=prefix.with_suffix('.exe.json'))
            command = commands.run(['cat', '/proc/%s/cmdline' % pid], privileged=True,
                                   evidence=prefix.with_suffix('.argv.json'))
            if executable['returncode'] or command['returncode']:
                existence = commands.run(['test', '-d', '/proc/%s' % pid], privileged=True,
                                         evidence=prefix.with_suffix('.exists.json'))
                if existence['returncode'] == 1 and not existence['stdout'] and not existence['stderr']:
                    observers.append({'pid': int(pid), 'classification': 'exited-before-inspection'})
                    continue
                vanished = True
                break
            arguments = command['stdout'].rstrip('\0').split('\0')
            exe = executable['stdout'].strip()
            name = next((n for n, path in KNOWN_READONLY_MONITORS.items()
                         if exe == path and arguments == [n]), None)
            if exe == CNMON and readonly_smi_arguments(arguments[1:]):
                observers.append({'pid': int(pid), 'executable': exe,
                                  'arguments': arguments[1:], 'classification': 'read-only-observer'})
            elif name and name in authorized_monitors():
                observers.append({'pid': int(pid), 'executable': exe, 'arguments': arguments,
                                  'agent': name, 'classification': 'read-only-monitor-agent',
                                  'authorized_by': 'CAMBRICON_KNOWN_READONLY_MONITORS'})
            else:
                raise RuntimeError('device handle is not a verified read-only cnmon observer')
        if not vanished:
            return observers
    raise RuntimeError('device handle owners changed before they could be verified')


def inspect_host(config, requested, commands, directory, *, allow_shared=None):
    directory.mkdir(parents=True, exist_ok=False)
    # Only the Base benchmark entry uses the environment opt-in.
    if allow_shared is None:
        allow_shared = os.environ.get('CAMBRICON_ALLOW_FOREIGN_OCCUPANCY') == '1'
    machine_info = commands.checked(machine_info_arguments(), timeout=30, evidence=directory / 'machine-info.json')
    machine_table = commands.checked(machine_table_arguments(), timeout=30, evidence=directory / 'machine-table.json')
    inventory = machine_inventory(machine_table['stdout'], machine_info['stdout'], config['expected_device_ids'])
    by_id = {row['host_physical_id']: row for row in inventory}
    devices = []
    for index in requested:
        if index not in by_id:
            raise RuntimeError('selected physical device absent')
        row = by_id[index]
        # Three samples one second apart: a resident tenant shows sustained
        # utilization or real memory, while a transient blip (a dying context,
        # a neighbor's one-shot kernel) shows utilization at only one instant.
        # This is the shared-host lesson from the BR166 adaptation: a single
        # instantaneous sample misjudges free cards.
        samples = []
        for attempt in range(OCCUPANCY_SAMPLES):
            query = commands.checked(card_info_arguments(index), timeout=30,
                                     evidence=directory / ('query-%d-%d.json' % (index, attempt)))
            parsed = parse_info(query['stdout'])
            if len(parsed) != 1 or parsed[0]['host_physical_id'] != index:
                raise RuntimeError('single-card query returned a different device')
            samples.append(parsed[0])
            if attempt + 1 < OCCUPANCY_SAMPLES:
                commands.run(['sleep', '1'], timeout=5)
        info = dict(samples[0])
        info['pci_bdf'] = row['pci_bdf']
        locked = runtime.locked_host_observation()
        if str(info['driver']).lstrip('v') != str(locked['driver']).lstrip('v'):
            raise RuntimeError('host driver differs from the locked observation')
        for extra in samples[1:]:
            for field in ('uuid', 'name', 'driver'):
                if extra.get(field) != info.get(field):
                    raise RuntimeError('identity drift between occupancy samples: ' + field)
        # N/A telemetry means the driver cannot see the card: treat it as
        # occupied/unknown, never as idle.
        utils = [s.get('utilization_percent') for s in samples]
        used_values = [s.get('used_memory_mib') for s in samples]
        memory_occupied = any((used or 0) > IDLE_RESERVE_MIB for used in used_values)
        sustained_utilization = (all(u is not None for u in utils)
                                 and all(u > 0 for u in utils))
        # Fail-closed: EVERY occupancy sample (and the inventory row) must carry
        # complete telemetry and the expected model. A sample whose telemetry
        # went N/A mid-sampling must fail the card, never count as "more idle"
        # (review finding M3, 2026-12-17: [fine, N/A, N/A] used to pass idle).
        for reading in [row] + samples:
            validate_health(reading)
            if reading.get('telemetry_unavailable'):
                raise RuntimeError('selected physical device %d has unavailable telemetry: %s' %
                                   (index, ', '.join(reading['telemetry_unavailable'])))
            if reading.get('name') != 'MLU590-M9':
                raise RuntimeError('unexpected Cambricon hardware model: ' + str(reading.get('name')))
        occupied = bool(memory_occupied or sustained_utilization)
        info['occupancy_samples'] = {'utilization_percent': utils, 'used_memory_mib': used_values,
                                     'idle_reserve_mib': IDLE_RESERVE_MIB}
        if occupied and not allow_shared:
            raise RuntimeError('selected physical device %d is occupied' % index)
        info.update(health_status='observed-clean', foreign_occupancy_observed=occupied, foreign_handles_authorized=allow_shared)
        for field in ('uuid', 'pci_bdf', 'total_memory_mib', 'name', 'driver'):
            if row.get(field) != info.get(field):
                raise RuntimeError('inventory/query identity drift: ' + field)
        info['host_device_node'] = card_node(index)
        # Driver convention (HWJ_0 /dev listing): cambricon_devN is char 508:N,
        # so the minor equals the card index; check_nodes re-verifies it from
        # the live node.
        info['device_minor'] = index
        devices.append({**info, 'container_node': info['host_device_node']})
    validate_device_set(devices)
    check_nodes(devices)
    observers, holders = {}, {}
    for device in devices:
        key = str(device['host_physical_id'])
        owners = inspect_handles(device, commands, directory, config.get('allow_readonly_smi_handles', False),
                                 allow_shared=allow_shared)
        if allow_shared:
            holders[key] = owners
            if owners:
                device['foreign_occupancy_observed'] = True
        else:
            observers[key] = owners
    result = {'schema_version': 1, 'status': 'passed', 'devices': devices,
              'foreign_handles_authorized': bool(allow_shared),
              'foreign_occupancy_observed': any(d.get('foreign_occupancy_observed') for d in devices),
              'holders': holders,
              'readonly_observers': observers,
              'authorized_monitors': sorted(authorized_monitors()),
              'selection': {'source': 'physical-device-ids', 'requested_ids': list(requested)},
              'machine_memory_unit': 'cnmon MiB (Physical Memory Usage total/used cross-checked inventory vs per-card query)'}
    (directory / 'summary.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    return result


def same_identity(first, second):
    fields = ('host_physical_id', 'uuid', 'pci_bdf', 'host_device_node', 'container_node',
              'device_minor', 'device_major')
    if [[d[k] for k in fields] for d in first['devices']] != [[d[k] for k in fields] for d in second['devices']]:
        raise RuntimeError('device identity changed after acquiring leases')
