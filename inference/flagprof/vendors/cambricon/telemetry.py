# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Cambricon device telemetry over host-side ``cnmon info`` text queries.

cnmon exposes no CSV mode, so the reader parses the indented label-value
grammar directly (the same grammar the Base vendor's cnmon.py covers; this
module is self-contained so the inference worker does not import the base
package). cnmon is absent from the container — like brsmi on Biren — so the
reader records an explicit 'unavailable' ReadError and the session degrades
to host-side sampling with the reason recorded in the inventory.
"""
import re
import subprocess

from flagprof.telemetry.nvml_compat import Metric, ReadError

CNMON_CANDIDATES = ('/usr/bin/cnmon', 'cnmon')

_CARD = re.compile(r'^Card\s+(\d+)\s*$')
_FIELD = re.compile(r'^(\s+)([A-Za-z][A-Za-z0-9 _./()-]*?)\s*:\s+(.*?)\s*$')
_SECTION = re.compile(r'^(\s+)([A-Za-z][A-Za-z0-9 _./()-]*?)\s*$')


def _cnmon_path():
    import shutil
    for candidate in CNMON_CANDIDATES:
        if '/' in candidate:
            import os
            if os.path.isfile(candidate):
                return candidate
        elif shutil.which(candidate):
            return shutil.which(candidate)
    raise ReadError('unavailable', 'cambricon: cnmon not present in this container; '
                    'record host-side samples or mount the tool')


def _clean(text):
    value = str(text).strip()
    if value.lower() in ('n/a', 'na', '[n/a]', '', 'not supported', 'unknown'):
        return None
    return value


def parse_info(raw):
    """Parse one ``cnmon info`` dump into per-card metric dicts."""
    records = []
    current = None
    section = None
    field_indent = None
    for line in raw.splitlines():
        card = _CARD.match(line)
        if card:
            current = {'host_physical_id': int(card.group(1))}
            records.append(current)
            section = None
            field_indent = None
            continue
        if current is None:
            continue
        field = _FIELD.match(line)
        if field:
            indent, label, text = len(field.group(1)), field.group(2).strip(), _clean(field.group(3))
            if field_indent is None:
                field_indent = indent
            lowered = label.lower()
            if indent == field_indent:
                section = None
                if lowered == 'uuid':
                    current['uuid'] = text
                elif lowered == 'product name':
                    current['name'] = text
                elif lowered == 'mlu average':
                    current['utilization_percent'] = text
            elif section == 'Physical Memory Usage':
                if lowered == 'total':
                    current['total_memory_mib'] = text
                elif lowered == 'used':
                    current['used_memory_mib'] = text
            elif section == 'Power' and lowered == 'usage':
                current['power_w'] = text
            elif section == 'Temperature' and lowered == 'chip':
                current['temperature_chip_c'] = text
            continue
        header = _SECTION.match(line)
        if header:
            section = header.group(2).strip()
    return [record for record in records if 'uuid' in record]


class CnmonReader:
    """Per-sample reader: one ``cnmon info`` invocation covers every card."""

    def __init__(self, devices='all', tool=None):
        self.tool = tool or _cnmon_path()
        self.devices = devices
        self.inventory = {'source': 'cambricon-cnmon', 'tool': self.tool}
        self.metrics = []
        self._calls = []
        self._cached_parse = None

    def refresh(self):
        try:
            proc = subprocess.run([self.tool, 'info'], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ReadError('read_error', 'cambricon: cnmon query failed: %s' % exc) from exc
        if proc.returncode:
            raise ReadError('read_error', 'cambricon: cnmon exited %d' % proc.returncode)
        records = parse_info(proc.stdout)
        if not records:
            raise ReadError('read_error', 'cambricon: cnmon output parsed to no device records')
        self._cached_parse = {record['host_physical_id']: record for record in records}
        return self._cached_parse

    def read_sample(self):
        cards = self.refresh()
        for physical, record in sorted(cards.items()):
            entity = 'card-%d' % physical
            values = (('utilization_percent', record.get('utilization_percent'), '%'),
                      ('used_memory_mib', record.get('used_memory_mib'), 'MiB'),
                      ('total_memory_mib', record.get('total_memory_mib'), 'MiB'),
                      ('power_w', record.get('power_w'), 'W'),
                      ('temperature_chip_c', record.get('temperature_chip_c'), 'C'))
            for name, value, unit in values:
                if value is None:
                    continue
                try:
                    numeric = float(str(value).split()[0])
                except ValueError:
                    continue
                self.metrics.append(Metric(name, unit, 'chip', 'cnmon', kind='instant', group='fast',
                                           value=numeric, entity=entity))
            if record.get('uuid'):
                self.metrics.append(Metric('identity.uuid', 'text', 'chip', 'cnmon', kind='instant',
                                           group='identity', value=record['uuid'], entity=entity))
        self._calls.append({'tool': self.tool, 'mode': 'info', 'cards': len(cards)})
