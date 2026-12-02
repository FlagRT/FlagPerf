# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Biren device telemetry over brsmi CSV queries, with pybrml identity.

The Biren stack ships no NVML-compatible library, so device telemetry reads
the driver's ``brsmi`` CSV interface instead. When the tool is absent from
the container (the usual case: the inference image carries the SDK but not
the driver tools) the provider raises the standard unavailable error and the
monitor degrades to host/procfs sampling with the reason recorded -- the
same graceful fallback the NVML-compat providers document.

Device identity comes from pybrml (``brmlDeviceGetUUID``): torch-br exposes
no framework UUID property, and brml enumerates the mounted card set in
ascending card order (asserted by the Base binding evidence).
"""
import csv
import shutil
import subprocess

from flagprof.telemetry.nvml_compat import ReadError

BRSMI_CANDIDATES = (
    '/usr/local/birensupa/driver/biren-smi/bin/brsmi',
    'brsmi',
)
QUERY = ('index,uuid,name,pci.bus_id,driver_version,memory.total,'
         'memory.used,utilization.gpu,temperature.gpu,power.usage')
IDLE_FIELDS = ('utilization.gpu', 'temperature.gpu', 'power.usage')


def _brsmi_path():
    for candidate in BRSMI_CANDIDATES:
        path = shutil.which(candidate) or (candidate if os.path.isfile(candidate) else None)
        if path:
            return path
    raise ReadError('unavailable', 'biren: brsmi not present in this container; '
                    'device telemetry stays at host/procfs level')


import os  # noqa: E402  (kept next to the path helper for readability)


class BrsmiReader:
    """Per-sample reader: one brsmi invocation returns every mounted card."""

    container_safe = False

    def __init__(self, devices='all', tool=None):
        self.tool = tool or _brsmi_path()
        self.inventory = {'source': 'biren-brsmi', 'tool': self.tool}
        self.metrics = []
        self.unavailable = {}
        rows = self._query()
        wanted = None if devices == 'all' else set(str(d) for d in devices)
        self.devices = []
        for row in rows:
            if wanted is not None and row['index'] not in wanted:
                continue
            self.devices.append(row)
        if not self.devices:
            raise ReadError('read_error', 'biren: no brsmi device row matches %r' % (devices,))
        from flagprof.telemetry.sampler import Call
        from flagprof.vendors.nvidia.telemetry import Metric  # shared metric type
        specs = (('biren.gpu.activity', '%', ('utilization.gpu',)),
                 ('memory.used', 'MiB', ('memory.used',)),
                 ('temperature.chip', 'C', ('temperature.gpu',)),
                 ('power.draw', 'W', ('power.usage',)))
        for name, unit, (field,) in specs:
            self.metrics.append(Metric(name, unit, 'chip', 'brsmi', kind='instant', group='fast',
                                       factor=1, original_unit='',
                                       busy_indicator=name == 'biren.gpu.activity',
                                       roles=('activity',) if name == 'biren.gpu.activity' else
                                             ('temperature',) if name == 'temperature.chip' else
                                             ('power',) if name == 'power.draw' else ()))
        self._calls = []
        for row in self.devices:
            entity = 'chip:' + row['uuid']
            self._calls.append(Call(entity + ':brsmi', entity, entity,
                                    tuple(n for n, _, _ in specs), self._read(row), 'fast', 'brsmi'))

    def _query(self):
        started = os.times()
        proc = subprocess.run([self.tool, 'gpu', '--query-gpu=' + QUERY,
                               '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, timeout=15)
        del started
        if proc.returncode != 0:
            raise ReadError('read_error', 'brsmi exited %d: %s'
                            % (proc.returncode, proc.stderr.strip()[:120]))
        rows = []
        for cells in csv.reader(proc.stdout.splitlines()):
            cells = [c.strip() for c in cells]
            if len(cells) != 10:
                continue
            row = dict(zip(('index', 'uuid', 'name', 'pci_bdf', 'driver', 'total_mib',
                            'used_mib', 'util', 'temperature', 'power'), cells))
            row['index'] = int(row['index'])
            row['uuid'] = row['uuid'].strip()
            rows.append(row)
        return rows

    def _read(self, row):
        from flagprof.telemetry.sampler import Observation
        from flagprof.vendors.nvidia.telemetry import raw_clock
        start = raw_clock()
        try:
            rows = {r['uuid']: r for r in self._query()}
            current = rows.get(row['uuid'])
            rc = 0 if current else 13
        except Exception as error:
            current, rc = None, 13
            detail = dict(returncode=13, error=str(error)[:120])
        else:
            detail = dict(returncode=rc)
        values = {'biren.gpu.activity': None, 'memory.used': None,
                  'temperature.chip': None, 'power.draw': None}
        miss = {}
        if current:
            def number(field):
                value = current.get(field)
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return None
            used, total = number('used_mib'), number('total_mib')
            values['memory.used'] = used if used is not None and used >= 0 else None
            for key, field in (('biren.gpu.activity', 'util'),
                               ('temperature.chip', 'temperature'),
                               ('power.draw', 'power')):
                value = number(field)
                if value is None or value < 0:
                    miss[key] = 'unavailable'  # brsmi N/A: occupied-unknown, never zero-filled
                else:
                    values[key] = value
        else:
            miss = {k: 'read_error' for k in values}
        end = raw_clock()
        return Observation(row['uuid'], values, start, end,
                           {k: v for k, v in miss.items() if v}, 'brsmi', detail=detail)

    def calls(self):
        return list(self._calls)


class BrsmiStack:
    """Same registration surface as the NVML-compat CompatibleStack."""

    def __init__(self, vendor, models):
        self.vendor = vendor
        self.models = {name.casefold() for name in models}

    def provider(self, devices='all', source='auto', processes=False):
        if source not in ('auto', 'brsmi'):
            raise ValueError(f'{self.vendor} telemetry source must be auto or brsmi')

        def probe(tool):
            reader = BrsmiReader(devices=devices, tool=tool)
            for row in reader.devices:
                self._check_model(row.get('name'))
            return reader

        tool = _brsmi_path()
        return probe(tool)

    def _check_model(self, name):
        if (name or '').strip().casefold() not in self.models:
            raise ReadError('unsupported', f'{self.vendor}: unrecognized device model {name!r}')

    def physical_identity(self, device):
        import torch
        try:
            import pybrml
            pybrml.brmlInit()
            uuids = []
            for index in range(pybrml.brmlDeviceGetCount()):
                handle = pybrml.brmlDeviceGetHandleByIndex(index)
                uuids.append(str(pybrml.brmlDeviceGetUUID(handle)).strip())
            index = getattr(device, 'index', 0) or 0
            wanted = uuids[index] if index < len(uuids) else None
        except Exception as error:
            return dict(status='unknown', reason=str(error)[:160])
        if not wanted:
            return dict(status='unknown', reason='framework device UUID unavailable')
        try:
            tool = _brsmi_path()
            rows = {r['uuid']: r for r in BrsmiReader(tool=tool)._query()}
            row = rows.get(wanted)
            if row is None:
                raise ReadError('read_error', f'no brsmi row for UUID {wanted!r}')
            return dict(entity='chip:' + wanted, uuid=wanted, index=row['index'],
                        model=row['name'], library=tool, logical_device=str(device),
                        source='brsmi', status='available')
        except ReadError as error:
            # brsmi may be absent from the container while pybrml still sees
            # the mounted set; the driver-order UUID stays the identity anchor.
            return dict(entity='chip:' + wanted, uuid=wanted,
                        logical_device=str(device), source='pybrml', status='available',
                        note=str(error)[:160])


STACK = BrsmiStack('biren', ('Biren166M',))
Provider = STACK.provider


def default_topology():
    return 'local'
