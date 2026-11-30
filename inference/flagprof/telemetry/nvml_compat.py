# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
# Licensed under the Apache License, Version 2.0.
"""NVML-ABI library discovery and physical-device matching.

The sampling process and target use the same adapter-supplied models and
library candidates. Sysconfig-based discovery also works under python -S.
"""
import ctypes as C

from .contract import ReadError


def candidate_libraries(extra=()):
    """Libraries to try, in order of preference.

    1. FLAGPROF_TELEMETRY_LIBRARY, an explicit operator override;
    2. vendor-specific ``extra`` paths (e.g. the XPU install tree);
    3. the platform loader's standard NVML sonames;
    4. the NVML-ABI library the running interpreter's own environment
       bundles under triton/backends/*/*/so (derived from sysconfig, so no
       installation path is hard-coded).
    """
    import glob
    import os
    import sysconfig
    candidates = []
    override = os.environ.get('FLAGPROF_TELEMETRY_LIBRARY')
    if override:
        candidates.append(override)
    candidates += [path for path in extra if path]
    candidates += ['/usr/lib64/libnvidia-ml.so', '/usr/lib/libnvidia-ml.so',
                   '/usr/lib64/libnvidia-ml.so.1', '/usr/lib/libnvidia-ml.so.1',
                   '/usr/local/lib64/libnvidia-ml.so', 'libnvidia-ml.so.1']
    try:
        purelib = sysconfig.get_paths()['purelib']
    except (KeyError, TypeError):
        purelib = None
    if purelib:
        candidates += sorted(glob.glob(purelib+'/triton/backends/*/*/so/libxpunvidia-ml.so'))
        candidates += sorted(glob.glob(purelib+'/triton/backends/*/*/so/libxpunvidia-ml.so.*'))
    return tuple(dict.fromkeys(candidates))


def checked(code, api):
    if code:
        raise ReadError('unsupported' if code in (3, 13) else 'read_error',
                        api + ': ' + str(code))


def open_library(path):
    lib = C.CDLL(path)
    checked(lib.nvmlInit_v2(), 'nvmlInit_v2')
    return lib


def close_library(lib):
    shutdown = getattr(lib, 'nvmlShutdown', None)
    if shutdown is not None:
        shutdown()


def nvml_string(lib, api, *args):
    value = C.create_string_buffer(128)
    checked(getattr(lib, api)(*args, value, len(value)), api)
    return value.value.decode()


def device_handles(lib):
    count = C.c_uint()
    checked(lib.nvmlDeviceGetCount_v2(C.byref(count)), 'nvmlDeviceGetCount_v2')
    for index in range(count.value):
        handle = C.c_void_p()
        checked(lib.nvmlDeviceGetHandleByIndex_v2(index, C.byref(handle)),
                'nvmlDeviceGetHandleByIndex_v2')
        yield index, handle, nvml_string(lib, 'nvmlDeviceGetUUID', handle)


def strip_prefix(uuid):
    """Canonical comparison key. The original spelling remains the entity ID."""
    value = str(uuid or '').strip().casefold()
    for prefix in ('gpu-', 'ppu-', 'p800-'):
        if value.startswith(prefix):
            return value[len(prefix):]
    return value


def match_uuid(candidates, wanted):
    body = strip_prefix(wanted)
    if body:
        matches = [(index, uuid) for index, uuid in enumerate(candidates)
                   if strip_prefix(uuid) == body]
        if len(matches) == 1:
            return matches[0]
    return None, None


class CompatibleStack:
    """Use the adapter's device models and library candidates on both sides of registration."""

    def __init__(self, vendor, models, library_paths=()):
        self.vendor = vendor
        self.models = {name.casefold() for name in models}
        self.library_paths = library_paths

    def _check_model(self, name):
        if name.strip().casefold() not in self.models:
            raise ReadError('unsupported', f'{self.vendor}: unrecognized device model {name!r}')

    def _try_libraries(self, probe):
        attempts = []
        for path in candidate_libraries(self.library_paths):
            try:
                return probe(path)
            except (OSError, AttributeError, ReadError, ValueError) as error:
                attempts.append(f'{path}: {error}')
        raise ReadError('read_error', f'{self.vendor} NVML-compatible library unavailable; '
                        f'tried {len(attempts)} path(s): ' + ' | '.join(attempts))

    def provider(self, devices='all', source='auto', processes=False):
        from flagprof.vendors.nvidia.telemetry import NVML
        if source not in ('auto', 'nvml'):
            raise ValueError(f'{self.vendor} telemetry source must be auto or nvml')

        def probe(path):
            seen = set()

            def validate_device(uuid, name):
                self._check_model(name)
                key = strip_prefix(uuid)
                if not key or key in seen:
                    raise ReadError('read_error', f'missing or ambiguous telemetry UUID {uuid!r}')
                seen.add(key)

            reader = NVML(devices=devices, library=path, processes=processes,
                          validate_device=validate_device)
            reader.inventory.update(source=self.vendor + '-nvml-compat', library=path)
            return reader

        return self._try_libraries(probe)

    def physical_identity(self, device):
        import torch
        try:
            props = torch.cuda.get_device_properties(device)
        except Exception as error:
            return dict(status='unknown', reason=str(error))
        wanted = str(getattr(props, 'uuid', '') or '')
        if not strip_prefix(wanted):
            return dict(status='unknown', reason='framework device UUID unavailable')

        def probe(path):
            lib = open_library(path)
            try:
                devices = list(device_handles(lib))
                index, uuid = match_uuid([row[2] for row in devices], wanted)
                if uuid is None:
                    raise ReadError('read_error', f'no unique device for framework UUID {wanted!r}')
                handle = devices[index][1]
                model = nvml_string(lib, 'nvmlDeviceGetName', handle)
                self._check_model(model)
                return dict(entity='chip:' + uuid, uuid=uuid, index=index, model=model, library=path,
                            logical_device=str(device), source='nvml-compat', status='available')
            finally:
                close_library(lib)

        try:
            return self._try_libraries(probe)
        except ReadError as error:
            return dict(status='unknown', reason=str(error), torch_uuid=wanted)
