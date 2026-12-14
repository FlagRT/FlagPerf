# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
# Licensed under the Apache License, Version 2.0.
"""Biren device telemetry via brsmi and target identity via pybrml."""
import csv
from functools import partial
import math
import os
import re
import shutil
import subprocess

from flagprof.telemetry.contract import Call, Metric, Observation, ReadError, raw_clock

BRSMI_CANDIDATES = ('/usr/local/birensupa/driver/biren-smi/bin/brsmi', 'brsmi')
QUERY = ('index,uuid,name,pci.bus_id,driver_version,memory.total,'
         'memory.used,utilization.gpu,temperature.gpu,power.usage')
FIELDS = ('index', 'uuid', 'name', 'pci', 'driver', 'total_mib', 'used_mib',
          'util', 'temperature', 'power')
METRICS = (
    ('util', Metric('biren.gpu.activity', '%', source_api='brsmi', busy_indicator=True, roles=('activity',))),
    ('used_mib', Metric('memory.used', 'B', source_api='brsmi', original_unit='MiB', factor=2**20)),
    ('total_mib', Metric('memory.total', 'B', source_api='brsmi', original_unit='MiB', factor=2**20)),
    ('temperature', Metric('temperature.chip', 'C', source_api='brsmi', roles=('temperature',))),
    ('power', Metric('power.draw', 'W', source_api='brsmi', roles=('power',))),
)
MISSING = {'', 'n/a', '[n/a]', 'na', 'unknown', 'not supported'}


def _brsmi_path():
    for candidate in BRSMI_CANDIDATES:
        path = shutil.which(candidate)
        if path:
            return path
    raise ReadError('unsupported', 'biren: brsmi not present in this container; '
                    'device telemetry stays at host/procfs level')


def _uuid(value):
    if isinstance(value, bytes):
        value = value.decode('ascii')
    text = str(value or '').strip().upper()
    if text.casefold() in MISSING or any(c.isspace() for c in text):
        raise ReadError('read_error', 'biren: missing or invalid device UUID')
    return text


def _pci(value):
    # SUPA may report a four-digit domain while brsmi uses eight.
    text = value.strip().lower()
    if not re.fullmatch(r'(?:[0-9a-f]{4}|[0-9a-f]{8}):[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]', text):
        raise ReadError('read_error', 'biren: invalid PCI bus ID')
    domain, rest = text.split(':', 1)
    return domain.zfill(8) + ':' + rest


def _identity(uuid):
    canonical = _uuid(uuid)
    return dict(entity='chip:' + canonical, uuid=canonical)


def _query(tool, index=None):
    args = [tool, 'gpu', '--query-gpu=' + QUERY, '--format=csv,noheader,nounits']
    if index is not None:
        args.extend(['-i', str(index)])
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=2 if index is not None else 15)
    except subprocess.TimeoutExpired as exc:
        raise ReadError('timeout', 'brsmi query timed out') from exc
    except (OSError, UnicodeError) as exc:
        raise ReadError('read_error', str(exc)) from exc
    if proc.returncode:
        raise ReadError('read_error', f'brsmi exited {proc.returncode}: {proc.stderr.strip()[:120]}')
    rows, indices, uuids, pcis = [], set(), set(), set()
    for cells in csv.reader(proc.stdout.splitlines()):
        if not cells:
            continue
        if len(cells) != len(FIELDS):
            raise ReadError('read_error', 'biren: malformed brsmi row')
        row = dict(zip(FIELDS, (value.strip() for value in cells)))
        if not row['index'].isascii() or not row['index'].isdecimal():
            raise ReadError('read_error', 'biren: invalid brsmi device index')
        row['index'] = int(row['index'])
        row.update(_identity(row['uuid']))
        row['pci'] = _pci(row['pci'])
        if row['index'] in indices or row['uuid'] in uuids or row['pci'] in pcis:
            raise ReadError('read_error', 'biren: duplicate brsmi device identity')
        indices.add(row['index'])
        uuids.add(row['uuid'])
        pcis.add(row['pci'])
        rows.append(row)
    if not rows:
        raise ReadError('read_error', 'biren: empty brsmi inventory')
    return rows


def _select(rows, devices):
    if devices == 'all':
        return rows
    selectors = devices.split(',') if isinstance(devices, str) else devices
    selected = []
    for selector in selectors:
        key = str(selector).strip().casefold()
        matches = [row for row in rows if key in (str(row['index']), row['uuid'].casefold())]
        if len(matches) != 1 or matches[0] in selected:
            raise ReadError('read_error', f'biren: missing or ambiguous device {selector!r}')
        selected.append(matches[0])
    if not selected:
        raise ReadError('read_error', 'biren: empty device selection')
    return selected


def _values(row):
    values, miss = {}, {}
    for field, metric in METRICS:
        raw = row[field]
        try:
            value = float(raw) * metric.factor
            if not math.isfinite(value) or value < 0 or (field == 'util' and value > 100):
                raise ValueError
            values[metric.name] = value
        except ValueError:
            values[metric.name] = None
            miss[metric.name] = 'unsupported' if raw.casefold() in MISSING else 'invalid'
    return values, miss


class BrsmiReader:
    """Discover once, then query each selected chip independently under the sampler."""
    container_safe = False

    def __init__(self, devices='all', tool=None):
        self.tool = tool or _brsmi_path()
        self.devices = _select(_query(self.tool), devices)
        self.metrics = [metric for _, metric in METRICS]
        self._calls = []
        entities, unavailable = [], {}
        for row in self.devices:
            entity = row['entity']
            _, missing = _values(row)
            if missing:
                unavailable[entity] = missing
            entities.append(dict(entity=entity, uuid=row['uuid'], index=row['index'],
                                 name=row['name'], pci=row['pci'], power_domain=entity))
            self._calls.append(Call(entity + ':brsmi', entity, entity,
                                    tuple(m.name for m in self.metrics), partial(self._read, row),
                                    source_api='brsmi'))
        drivers = {row['driver'] for row in self.devices}
        self.inventory = dict(source='biren-brsmi', tool=self.tool, library=self.tool,
                              driver_version=next(iter(drivers)) if len(drivers) == 1 else None,
                              entities=entities, unavailable=unavailable, container_safe=self.container_safe)

    def _read(self, row):
        start = raw_clock()
        entity = row['entity']
        detail = {}
        try:
            current = _select(_query(self.tool, row['index']), [row['index']])[0]
            if any(row[key] != current[key] for key in ('uuid', 'name', 'pci', 'driver')):
                raise ReadError('read_error', 'biren: device identity changed during sampling')
            values, miss = _values(current)
        except ReadError as error:
            values = {metric.name: None for metric in self.metrics}
            miss = {name: error.reason for name in values}
            detail['error'] = str(error)
        return Observation(entity, values, start, raw_clock(), miss, 'brsmi', detail=detail)

    def calls(self):
        return list(self._calls)


def _logical_binding(device):
    import pybrml
    if isinstance(device, str):
        kind, sep, ordinal = device.partition(':')
        if sep and (not ordinal.isascii() or not ordinal.isdecimal() or str(int(ordinal)) != ordinal):
            raise ValueError('invalid supa ordinal')
        index = int(ordinal) if sep else None
    else:
        kind, index = device.type, device.index
    if kind != 'supa':
        raise ValueError('expected a supa device')
    if index is None:
        import torch
        index = torch.supa.current_device()
    pybrml.brmlInit()
    try:
        count = pybrml.brmlDeviceGetCount()
        count = getattr(count, 'value', count)
        uuids = [_uuid(pybrml.brmlDeviceGetUUID(pybrml.brmlDeviceGetHandleByIndex(i)))
                 for i in range(count)]
        if len(set(uuids)) != count:
            raise ValueError('ambiguous pybrml UUIDs')
        # pybrml enumerates mounted slots in driver order, before the runtime mask.
        visible = os.environ.get('SUPA_VISIBLE_DEVICES')
        slots = list(range(count))
        if visible is not None:
            tokens = [token.strip() for token in visible.split(',')]
            if not all(token.isascii() and token.isdecimal() for token in tokens):
                raise ValueError('invalid SUPA_VISIBLE_DEVICES mask')
            slots = [int(token) for token in tokens]
            if len(set(slots)) != len(slots) or any(i >= count for i in slots):
                raise ValueError('unresolved SUPA_VISIBLE_DEVICES mapping')
        if type(index) is not int or not 0 <= index < len(slots):
            raise ValueError('supa ordinal outside the visible device set')
        mounted = slots[index]
        return dict(_identity(uuids[mounted]), runtime_ordinal=index, mounted_index=mounted,
                    logical_device=f'supa:{index}')
    finally:
        shutdown = getattr(pybrml, 'brmlShutdown', None)
        if shutdown is not None:
            shutdown()


class BrsmiStack:
    def __init__(self, vendor, models):
        self.vendor = vendor
        self.models = {name.casefold() for name in models}

    def provider(self, devices='all', source='auto', processes=False):
        if source not in ('auto', 'brsmi'):
            raise ValueError(f'{self.vendor} telemetry source must be auto or brsmi')
        reader = BrsmiReader(devices=devices)
        for row in reader.devices:
            self._check_model(row['name'])
        return reader

    def _check_model(self, name):
        if name.casefold() not in self.models:
            raise ReadError('unsupported', f'{self.vendor}: unrecognized device model {name!r}')

    def physical_identity(self, device):
        try:
            binding = _logical_binding(device)
            try:
                tool = _brsmi_path()
            except ReadError as error:
                # Only a missing tool permits using the mounted pybrml inventory alone.
                if error.reason not in ('unsupported', 'unavailable'):
                    raise
                return dict(binding, source='pybrml', status='available', note=str(error))
            matches = [row for row in _query(tool) if row['entity'] == binding['entity']]
            if len(matches) != 1:
                raise ReadError('read_error', 'biren: no unique brsmi match for the pybrml UUID')
            row = matches[0]
            self._check_model(row['name'])
            return dict(binding, index=row['index'], pci_bdf=row['pci'],
                        model=row['name'], library=tool,
                        source='brsmi', status='available')
        except Exception as error:
            return dict(status='unknown', reason=str(error)[:160])


STACK = BrsmiStack('biren', ('Biren166M',))
Provider = STACK.provider


def default_topology():
    return 'local'
