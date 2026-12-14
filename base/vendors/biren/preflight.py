# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Strict Biren host inventory and occupancy checks; imports never query devices.

brsmi exposes an nvidia-smi-style machine-readable CSV query, so the inventory
is one full ``gpu --query-gpu`` dump plus one fresh ``-i <index>`` query per
selected card, parsed by the same grammar the monitor uses.
"""
import json
import math
import os
from pathlib import Path
import stat

from base.vendors.biren import runtime
from base.vendors.biren.provider import (
    CONTROL_NODE, KNOWN_READONLY_MONITORS, authorized_monitors, card_node,
    validate_device_set, validate_pci_bdf, validate_uuid,
)

BRSMI = '/usr/local/birensupa/driver/biren-smi/bin/brsmi'

QUERY_FIELDS = ('index', 'name', 'uuid', 'serial', 'pci.bus_id', 'driver_version',
                'memory.total', 'memory.used', 'utilization.gpu', 'temperature.gpu',
                'power.usage', 'power.limit', 'clock.spc', 'clock.mem')

# Cards on shared hosts may hold driver reserve or foreign allocations while
# otherwise idle; a live compute context exceeds this threshold (torch context
# alone measured >= 900 MiB on BR166).
IDLE_RESERVE_MIB = 2048


def query_arguments(index=None):
    arguments = [BRSMI, 'gpu',
                 '--query-gpu=' + ','.join(QUERY_FIELDS),
                 '--format=csv,noheader,nounits']
    if index is not None:
        arguments += ['-i', str(index)]
    return arguments


def _integer(value, label):
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        raise ValueError('invalid %s value: %r' % (label, value))
    return parsed


def _number(value, label):
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError):
        raise ValueError('invalid %s value: %r' % (label, value))
    if not math.isfinite(parsed):
        raise ValueError('invalid %s value: %r' % (label, value))
    return parsed


UNAVAILABLE = ('n/a', 'na', '[n/a]', '', 'not supported', 'unknown')


def _optional(value, parser, label):
    """Parse a field brsmi can report as N/A (driver lost the device).

    N/A is preserved as None and never coerced to zero: a card whose telemetry
    is unreadable must not look idle to occupancy checks.
    """
    text = str(value).strip()
    if text.lower() in UNAVAILABLE:
        return None
    return parser(text, label)


def parse_query(raw):
    """Parse one brsmi CSV dump into ordered device records."""
    rows = []
    lines = [line for line in raw.splitlines() if line.strip()]
    if not lines:
        raise ValueError('empty brsmi query output')
    for line in lines:
        cells = [cell.strip() for cell in line.split(',')]
        if len(cells) != len(QUERY_FIELDS):
            raise ValueError('brsmi row has %d cells, expected %d' % (len(cells), len(QUERY_FIELDS)))
        record = dict(zip(
            ('host_physical_id', 'name', 'uuid', 'serial', 'pci_bdf', 'driver',
             'total_memory_mib', 'used_memory_mib', 'utilization_percent',
             'temperature_c', 'power_w', 'power_limit_w', 'clock_spc_mhz', 'clock_mem_mhz'),
            cells))
        record['host_physical_id'] = _integer(record['host_physical_id'], 'index')
        record['uuid'] = validate_uuid(record['uuid'])
        record['pci_bdf'] = validate_pci_bdf(record['pci_bdf'])
        record['total_memory_mib'] = _integer(record['total_memory_mib'], 'memory.total')
        record['used_memory_mib'] = _integer(record['used_memory_mib'], 'memory.used')
        record['utilization_percent'] = _optional(record['utilization_percent'], _integer, 'utilization.gpu')
        record['temperature_c'] = _optional(record['temperature_c'], _number, 'temperature.gpu')
        record['power_w'] = _optional(record['power_w'], _number, 'power.usage')
        record['power_limit_w'] = _optional(record['power_limit_w'], _number, 'power.limit')
        record['clock_spc_mhz'] = _optional(record['clock_spc_mhz'], _integer, 'clock.spc')
        record['clock_mem_mhz'] = _optional(record['clock_mem_mhz'], _integer, 'clock.mem')
        record['host_device_node'] = card_node(record['host_physical_id'])
        # Driver convention (BR_0 /dev/biren listing): card_N is char 508:N,
        # so the minor equals the card index; check_nodes re-verifies it from
        # the live node.
        record['device_minor'] = record['host_physical_id']
        record['telemetry_unavailable'] = [key for key in
                                           ('utilization_percent', 'temperature_c', 'power_w',
                                            'power_limit_w', 'clock_spc_mhz', 'clock_mem_mhz')
                                           if record[key] is None]
        if not 0 <= record['used_memory_mib'] <= record['total_memory_mib'] or record['total_memory_mib'] <= 0:
            raise ValueError('invalid memory telemetry range for card %d' % record['host_physical_id'])
        if record['utilization_percent'] is not None and not 0 <= record['utilization_percent'] <= 100:
            raise ValueError('invalid utilization range for card %d' % record['host_physical_id'])
        rows.append(record)
    for field in ('host_physical_id', 'uuid', 'pci_bdf'):
        if len({row[field] for row in rows}) != len(rows):
            raise ValueError('duplicate machine identity: ' + field)
    return rows


def machine_inventory(raw, expected_ids):
    rows = parse_query(raw)
    if sorted(row['host_physical_id'] for row in rows) != sorted(expected_ids):
        raise RuntimeError('host physical inventory differs from the configured inventory')
    return rows


def check_nodes(devices, control=CONTROL_NODE):
    for device in devices:
        info = Path(device['host_device_node']).lstat()
        if not stat.S_ISCHR(info.st_mode):
            raise RuntimeError('card node is not a character device: ' + device['host_device_node'])
        if os.minor(info.st_rdev) != device['host_physical_id']:
            raise RuntimeError('card node minor differs from the queried index')
        device['device_major'] = os.major(info.st_rdev)
        device['device_minor'] = os.minor(info.st_rdev)
    if not stat.S_ISCHR(Path(control).lstat().st_mode):
        raise RuntimeError('missing Biren management character device ' + control)


def readonly_smi_arguments(arguments):
    """True for the read-only brsmi query forms; never for set/reset/drain."""
    if not arguments:
        return False
    if arguments[0] != 'gpu':
        return False
    lowered = [str(item).lower() for item in arguments]
    if any(item in lowered for item in ('set', 'reset', 'drain', '-r', '--fg')):
        return False
    return (any(item.startswith('--query-gpu') for item in lowered) and
            any(item == '--format' or item.startswith('--format=') for item in lowered))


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
            if exe == BRSMI and readonly_smi_arguments(arguments[1:]):
                observers.append({'pid': int(pid), 'executable': exe,
                                  'arguments': arguments[1:], 'classification': 'read-only-observer'})
            elif name and name in authorized_monitors():
                observers.append({'pid': int(pid), 'executable': exe, 'arguments': arguments,
                                  'agent': name, 'classification': 'read-only-monitor-agent',
                                  'authorized_by': 'BIREN_KNOWN_READONLY_MONITORS'})
            else:
                raise RuntimeError('device handle is not a verified read-only brsmi observer')
        if not vanished:
            return observers
    raise RuntimeError('device handle owners changed before they could be verified')


def inspect_host(config, requested, commands, directory, *, allow_shared=None):
    directory.mkdir(parents=True, exist_ok=False)
    # Only the Base benchmark entry uses the environment opt-in.
    if allow_shared is None:
        allow_shared = os.environ.get('BIREN_ALLOW_FOREIGN_OCCUPANCY') == '1'
    machine = commands.checked(query_arguments(), timeout=15, evidence=directory / 'machine.json')
    inventory = machine_inventory(machine['stdout'], config['expected_device_ids'])
    by_id = {row['host_physical_id']: row for row in inventory}
    devices = []
    for index in requested:
        if index not in by_id:
            raise RuntimeError('selected physical device absent')
        row = by_id[index]
        query = commands.checked(query_arguments(index), timeout=15,
                                 evidence=directory / ('query-%d.json' % index))
        parsed = parse_query(query['stdout'])
        if len(parsed) != 1 or parsed[0]['host_physical_id'] != index:
            raise RuntimeError('single-card query returned a different device')
        info = dict(parsed[0])
        locked = runtime.locked_host_observation()
        if info['driver'] != locked['driver']:
            raise RuntimeError('host driver differs from the locked observation')
        for reading in (row, info):
            if reading['telemetry_unavailable']:
                raise RuntimeError('selected physical device %d has unavailable telemetry: %s' %
                                   (index, ', '.join(reading['telemetry_unavailable'])))
            if any(reading[key] < 0 for key in ('power_w', 'power_limit_w', 'clock_spc_mhz', 'clock_mem_mhz')):
                raise RuntimeError('invalid power or clock telemetry for device %d' % index)
            if reading['name'] != 'Biren166M':
                raise RuntimeError('unexpected Biren hardware model: ' + reading['name'])
        occupied = any(d['utilization_percent'] != 0 or d['used_memory_mib'] > IDLE_RESERVE_MIB
                       for d in (row, info))
        if occupied and not allow_shared:
            raise RuntimeError('selected physical device %d is occupied' % index)
        info.update(foreign_occupancy_observed=occupied, foreign_handles_authorized=allow_shared)
        for field in ('uuid', 'pci_bdf', 'total_memory_mib', 'name', 'driver'):
            if row[field] != info[field]:
                raise RuntimeError('inventory/query identity drift: ' + field)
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
              'foreign_handles_authorized': allow_shared, 'holders': holders,
              'foreign_occupancy_observed': any(d.get('foreign_occupancy_observed') for d in devices),
              'readonly_observers': observers,
              'authorized_monitors': sorted(authorized_monitors()),
              'selection': {'source': 'physical-device-ids', 'requested_ids': list(requested)},
              'machine_memory_unit': 'brsmi MiB (memory.total/used cross-checked inventory vs per-card query)'}
    (directory / 'summary.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    return result


def same_identity(first, second):
    fields = ('host_physical_id', 'uuid', 'pci_bdf', 'host_device_node', 'container_node',
              'device_minor', 'device_major')
    if [[d[k] for k in fields] for d in first['devices']] != [[d[k] for k in fields] for d in second['devices']]:
        raise RuntimeError('device identity changed after acquiring leases')
