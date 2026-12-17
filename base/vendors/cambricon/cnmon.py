# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Single cnmon text parser shared by preflight, monitor and identity checks.

cnmon reports an indented ``label : value`` format (no CSV mode):

    Card 0
        Product Name        : MLU590-M9     <- 8-space field of the card
        Health State                        <- 8-space section header (no colon)
            Device          : Good          <- 12-space field of the section

so records are keyed by indentation depth, never by line number. Any missing
or ``N/A`` value stays absent (None) and is never coerced to zero: a card whose
telemetry is unreadable must not look idle to occupancy checks. A structural
format change fails loudly instead of silently producing empty records.
"""
import re

CNMON = '/usr/bin/cnmon'

UNAVAILABLE = ('n/a', 'na', '[n/a]', '', 'not supported', 'unknown')

_CARD = re.compile(r'^Card\s+(\d+)\s*$')
_FIELD = re.compile(r'^(\s+)([A-Za-z][A-Za-z0-9 _./()-]*?)\s*:\s+(.*?)\s*$')
_SECTION = re.compile(r'^(\s+)([A-Za-z][A-Za-z0-9 _./()-]*?)\s*$')


def _clean(value):
    text = str(value).strip()
    # cnmon can attach a unit to an unavailable reading ("N/A W", "N/A MiB"):
    # treat any whitespace-token-separated leading unavailable marker as
    # missing telemetry instead of raising in the numeric parsers.
    if text.lower() in UNAVAILABLE or text.lower().split()[:1] in ([t] for t in UNAVAILABLE if t):
        return None
    return text


def _integer(text, label):
    if text is None:
        return None
    match = re.fullmatch(r'(-?\d+)\s*(MiB|KB|%)?', text)
    if not match:
        raise ValueError('invalid %s value: %r' % (label, text))
    return int(match.group(1))


def _number(text, label):
    if text is None:
        return None
    match = re.fullmatch(r'(-?\d+(?:\.\d+)?)\s*(W|C)?', text)
    if not match:
        raise ValueError('invalid %s value: %r' % (label, text))
    return float(match.group(1))


def parse_info(raw):
    """Parse one ``cnmon info`` dump (one or many cards) into ordered records.

    Every record carries the identity and health fields plus whatever telemetry
    the dump contained; fields the text lacks are simply absent, never zero.
    """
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
            if indent == field_indent:
                section = None
            lowered = label.lower()
            if indent == field_indent:
                if lowered == 'product name':
                    current['name'] = text
                elif lowered == 'uuid':
                    current['uuid'] = text
                elif lowered == 'sn':
                    current['serial'] = text
                elif lowered == 'firmware':
                    current['firmware'] = text
                elif lowered == 'driver':
                    current['driver'] = text
                elif lowered == 'compute mode':
                    current['compute_mode'] = text
                elif lowered == 'mode':
                    current['mode'] = text
                elif lowered == 'bus num':
                    current['pci_bus_num'] = text
                elif lowered == 'domain id':
                    current['pci_domain'] = text
            else:
                if section == 'Health State':
                    if lowered == 'device':
                        current['health_device'] = text
                    elif lowered == 'driver':
                        current['health_driver'] = text
                elif section == 'Utilization' and lowered == 'mlu average':
                    current['utilization_percent'] = _integer(text, 'MLU Average')
                elif section == 'Physical Memory Usage':
                    if lowered == 'total':
                        current['total_memory_mib'] = _integer(text, 'memory total')
                    elif lowered == 'used':
                        current['used_memory_mib'] = _integer(text, 'memory used')
                elif section == 'Power':
                    if lowered == 'usage':
                        current['power_w'] = _number(text, 'power usage')
                    elif lowered == 'cap':
                        current['power_limit_w'] = _number(text, 'power cap')
                elif section == 'Temperature':
                    if lowered == 'board':
                        current['temperature_board_c'] = _number(text, 'board temperature')
                    elif lowered == 'chip':
                        current['temperature_chip_c'] = _number(text, 'chip temperature')
            continue
        header = _SECTION.match(line)
        if header and current is not None:
            section = header.group(2).strip()
    for record in records:
        if 'uuid' not in record:
            raise ValueError('cnmon record for card %r has no UUID line' % record.get('host_physical_id'))
        # Canonical form matches provider.validate_uuid (uppercase): every
        # identity comparison across preflight/container/toolkit sees one case.
        record['uuid'] = validate_uuid(record['uuid'])
        # Range validation mirrors the biren parse_query gates (reviewer fix):
        # a corrupt cnmon line must fail loudly, never look like a valid idle
        # card to the occupancy checks.
        if record.get('utilization_percent') is not None and not 0 <= record['utilization_percent'] <= 100:
            raise ValueError('invalid utilization range for card %d' % record['host_physical_id'])
        if (record.get('used_memory_mib') is not None and record.get('total_memory_mib') is not None
                and not 0 <= record['used_memory_mib'] <= record['total_memory_mib']):
            raise ValueError('invalid memory telemetry range for card %d' % record['host_physical_id'])
        record['telemetry_unavailable'] = [key for key in (
            'utilization_percent', 'used_memory_mib', 'total_memory_mib',
            'power_w', 'temperature_chip_c') if record.get(key) is None]
    return records


def parse_bus_id_all(raw, expected_ids):
    """Parse the all-card ``cnmon`` table into {physical_id: bus_id}.

    The table puts the card number and its Bus-Id on one row:
    ``| 0     /   MLU590-M9    v1.5.0 |         0000:4F:00.0 | ...``
    """
    rows = {}
    for line in raw.splitlines():
        row = re.match(r'^\|\s*(\d+)\s+/\s+\S+.*?\|\s*([0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7])\s*\|', line)
        if row:
            physical = int(row.group(1))
            if physical in rows:
                raise ValueError('duplicate cnmon table row for card %d' % physical)
            rows[physical] = row.group(2).lower()
    if sorted(rows) != sorted(expected_ids):
        raise ValueError('cnmon table rows differ from the configured inventory')
    return rows


def machine_inventory(raw_bus, raw_info, expected_ids):
    """Join the all-card table Bus-Id into the all-card info records."""
    records = parse_info(raw_info)
    if sorted(record['host_physical_id'] for record in records) != sorted(expected_ids):
        raise RuntimeError('cnmon inventory differs from the configured inventory')
    for field in ('host_physical_id', 'uuid', 'serial'):
        # serial is conditional hardware inventory: some cnmon builds omit the
        # SN line entirely. Uniqueness is checked only when the field is
        # present, so an all-absent column cannot fake a duplicate collision
        # (review minor, 2026-12-17). host_physical_id and uuid are required.
        values = [record.get(field) for record in records]
        if field != 'serial' and any(v is None for v in values):
            raise ValueError('missing machine identity: ' + field)
        if len({v for v in values if v is not None}) != len([v for v in values if v is not None]):
            raise ValueError('duplicate machine identity: ' + field)
    bus_ids = parse_bus_id_all(raw_bus, expected_ids)
    for record in records:
        record['pci_bdf'] = bus_ids[record['host_physical_id']]
    return records


def validate_uuid(value):
    if isinstance(value, bytes):
        value = value.decode('ascii')
    text = str(value or '').strip().upper()
    if (not text or text.lower() in ('n/a', '[n/a]', 'na', 'unknown', 'not supported')
            or any(character.isspace() for character in text)):
        raise ValueError('invalid Cambricon device UUID: %r' % (value,))
    return text
