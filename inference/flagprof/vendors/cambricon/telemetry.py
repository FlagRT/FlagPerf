# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
# Licensed under the Apache License, Version 2.0.
"""Cambricon device telemetry via host-side cnmon text queries.

cnmon exposes no CSV mode, so the reader parses the indented label-value
grammar (`cnmon info` prints per-card blocks: 'Card N' at column 0, top-level
fields at 8-space indent, section headers like 'Health State' with their
fields at 12-space indent). Reads are attributed by the card UUID: discovery
records (index, uuid, name, driver) per card, and every per-card re-read
verifies those identity fields are unchanged.

cnmon is absent from the container — the reader raises an explicit
'unsupported' ReadError and the monitor falls back to host/procfs sampling
with the reason recorded in inventory (mirroring the biren degradation path).
"""
from functools import partial
import math
import os
import re
import shutil
import subprocess

from flagprof.telemetry.contract import Call, Metric, Observation, ReadError, raw_clock

CNMON_CANDIDATES = ('/usr/bin/cnmon', 'cnmon')
METRICS = (
    ('util', Metric('cambricon.gpu.activity', '%', source_api='cnmon', busy_indicator=True, roles=('activity',))),
    ('used_mib', Metric('memory.used', 'B', source_api='cnmon', original_unit='MiB', factor=2**20)),
    ('total_mib', Metric('memory.total', 'B', source_api='cnmon', original_unit='MiB', factor=2**20)),
    ('temperature', Metric('temperature.chip', 'C', source_api='cnmon', roles=('temperature',))),
    ('power', Metric('power.draw', 'W', source_api='cnmon', roles=('power',))),
)
MISSING = {'', 'n/a', '[n/a]', 'na', 'unknown', 'not supported'}

_CARD = re.compile(r'^Card\s+(\d+)\s*$')
_FIELD = re.compile(r'^(\s+)([A-Za-z][A-Za-z0-9 _./()-]*?)\s*:\s+(.*?)\s*$')
_SECTION = re.compile(r'^(\s+)([A-Za-z][A-Za-z0-9 _./()-]*?)\s*$')


def _cnmon_path():
    for candidate in CNMON_CANDIDATES:
        path = shutil.which(candidate)
        if path:
            return path
    raise ReadError('unsupported', 'cambricon: cnmon not present in this container; '
                    'device telemetry stays at host/procfs level')


def _uuid(value):
    if isinstance(value, bytes):
        value = value.decode('ascii')
    text = str(value or '').strip().upper()
    if text.casefold() in MISSING or any(c.isspace() for c in text):
        raise ReadError('read_error', 'cambricon: missing or invalid device UUID')
    return text


def _identity(uuid):
    canonical = _uuid(uuid)
    return dict(entity='chip:' + canonical, uuid=canonical)


def _parse_info(raw):
    """Parse a ``cnmon info`` dump into per-card raw-field dicts."""
    records = []
    current = None
    section = None
    field_indent = None
    for line in raw.splitlines():
        card = _CARD.match(line)
        if card:
            current = {'index': int(card.group(1))}
            records.append(current)
            section = None
            field_indent = None
            continue
        if current is None:
            continue
        field = _FIELD.match(line)
        if field:
            indent, label, text = len(field.group(1)), field.group(2).strip(), field.group(3).strip()
            if field_indent is None:
                field_indent = indent
            lowered = label.lower()
            if indent == field_indent:
                section = None
                if lowered == 'uuid':
                    current['uuid'] = text
                elif lowered == 'product name':
                    current['name'] = text
                elif lowered == 'driver':
                    current['driver'] = text
            elif section == 'Utilization' and lowered == 'mlu average':
                current['util'] = text.replace('%', '').strip()
            elif section == 'Physical Memory Usage':
                if lowered == 'total':
                    current['total_mib'] = text.replace('MiB', '').strip()
                elif lowered == 'used':
                    current['used_mib'] = text.replace('MiB', '').strip()
            elif section == 'Power' and lowered == 'usage':
                current['power'] = text.replace('W', '').strip()
            elif section == 'Temperature' and lowered == 'chip':
                current['temperature'] = text.replace('C', '').strip()
            continue
        header = _SECTION.match(line)
        if header:
            section = header.group(2).strip()
    return records


def _query(tool, index=None):
    args = [tool, 'info']
    if index is not None:
        args.extend(['-c', str(index)])
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=2 if index is not None else 15)
    except subprocess.TimeoutExpired as exc:
        raise ReadError('timeout', 'cnmon query timed out') from exc
    except (OSError, UnicodeError) as exc:
        raise ReadError('read_error', str(exc)) from exc
    if proc.returncode:
        raise ReadError('read_error', f'cnmon exited {proc.returncode}: {proc.stderr.strip()[:120]}')
    rows, indices, uuids = [], set(), set()
    for raw in _parse_info(proc.stdout):
        if 'uuid' not in raw or 'name' not in raw:
            raise ReadError('read_error', 'cambricon: cnmon card block missing identity fields')
        row = dict(raw)
        row.update(_identity(row['uuid']))
        if row['index'] in indices or row['uuid'] in uuids:
            raise ReadError('read_error', 'cambricon: duplicate cnmon device identity')
        indices.add(row['index'])
        uuids.add(row['uuid'])
        rows.append(row)
    if not rows:
        raise ReadError('read_error', 'cambricon: empty cnmon inventory')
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
            raise ReadError('read_error', f'cambricon: missing or ambiguous device {selector!r}')
        selected.append(matches[0])
    if not selected:
        raise ReadError('read_error', 'cambricon: empty device selection')
    return selected


def _values(row):
    values, miss = {}, {}
    for field, metric in METRICS:
        raw = str(row.get(field, '')).strip()
        try:
            if raw.casefold() in MISSING:
                raise ValueError
            value = float(raw) * metric.factor
            if not math.isfinite(value) or value < 0 or (field == 'util' and value > 100):
                raise ValueError
            values[metric.name] = value
        except ValueError:
            values[metric.name] = None
            miss[metric.name] = 'unsupported' if raw.casefold() in MISSING else 'invalid'
    return values, miss


class CnmonReader:
    """Discover once, then query each selected chip independently under the sampler."""
    container_safe = False

    def __init__(self, devices='all', tool=None):
        self.tool = tool or _cnmon_path()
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
                                 name=row['name'], power_domain=entity))
            self._calls.append(Call(entity + ':cnmon', entity, entity,
                                    tuple(m.name for m in self.metrics), partial(self._read, row),
                                    source_api='cnmon'))
        drivers = {row.get('driver') for row in self.devices}
        self.inventory = dict(source='cambricon-cnmon', tool=self.tool, library=self.tool,
                              driver_version=next(iter(drivers)) if len(drivers) == 1 else None,
                              entities=entities, unavailable=unavailable,
                              container_safe=self.container_safe)

    def _read(self, row):
        start = raw_clock()
        entity = row['entity']
        detail = {}
        try:
            current = _select(_query(self.tool, row['index']), [row['index']])[0]
            if any(row.get(key) != current.get(key) for key in ('entity', 'name', 'driver')):
                raise ReadError('read_error', 'cambricon: device identity changed during sampling')
            values, miss = _values(current)
        except ReadError as error:
            values = {metric.name: None for metric in self.metrics}
            miss = {name: error.reason for name in values}
            detail['error'] = str(error)
        return Observation(entity, values, start, raw_clock(), miss, 'cnmon', detail=detail)

    def calls(self):
        return list(self._calls)


def _logical_binding(device):
    """Bind a runtime mlu ordinal to the framework-reported UUID.

    torch.mlu enumerates the visible devices from 0; device_properties(i).uuid
    equals the cnmon UUID of the corresponding host card (day-1 allocation
    attribution, HWJ_0 2026-12-14). The host cnmon join by UUID supplies the
    physical index, PCI bus id and model.
    """
    import torch
    import torch_mlu  # noqa: F401  (registers the mlu namespace)
    if isinstance(device, str):
        kind, sep, ordinal = device.partition(':')
        if sep and (not ordinal.isascii() or not ordinal.isdecimal() or str(int(ordinal)) != ordinal):
            raise ValueError('invalid mlu ordinal')
        index = int(ordinal) if sep else None
    else:
        kind, index = device.type, device.index
    if kind != 'mlu':
        raise ValueError('expected an mlu device')
    if index is None:
        index = torch.mlu.current_device()
    count = torch.mlu.device_count()
    if type(index) is not int or not 0 <= index < count:
        raise ValueError('mlu ordinal outside the visible device set')
    uuids = [_uuid(torch.mlu.get_device_properties(i).uuid) for i in range(count)]
    if len(set(uuids)) != count:
        raise ValueError('ambiguous torch.mlu UUIDs')
    return dict(_identity(uuids[index]), runtime_ordinal=index, logical_device='mlu:' + str(index))


class CnmonStack:
    def __init__(self, vendor, models):
        self.vendor = vendor
        self.models = {name.casefold() for name in models}

    def provider(self, devices='all', source='auto', processes=False):
        if source not in ('auto', 'cnmon'):
            raise ValueError(f'{self.vendor} telemetry source must be auto or cnmon')
        reader = CnmonReader(devices=devices)
        for row in reader.devices:
            self._check_model(row['name'])
        return reader

    def _check_model(self, name):
        if str(name).casefold() not in self.models:
            raise ReadError('unsupported', f'{self.vendor}: unrecognized device model {name!r}')

    def physical_identity(self, device):
        try:
            binding = _logical_binding(device)
            try:
                tool = _cnmon_path()
            except ReadError as error:
                if error.reason not in ('unsupported', 'unavailable'):
                    raise
                return dict(binding, source='torch.mlu', status='available', note=str(error))
            matches = [row for row in _query(tool) if row['entity'] == binding['entity']]
            if len(matches) != 1:
                raise ReadError('read_error', 'cambricon: no unique cnmon match for the torch.mlu UUID')
            row = matches[0]
            self._check_model(row['name'])
            return dict(binding, index=row['index'], model=row['name'], library=tool,
                        source='cnmon', status='available')
        except Exception as error:
            return dict(status='unknown', reason=str(error)[:160])


STACK = CnmonStack('cambricon', ('MLU590-M9',))
Provider = STACK.provider


def default_topology():
    return 'local'
