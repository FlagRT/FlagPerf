# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Standard-library correlation and recorded trace support."""

import importlib
import os
from functools import lru_cache
import shutil


def vendor_names():
    from flagprof.registry import Registry
    return Registry.builtin_ids('vendor')


def monitored_vendors():
    from flagprof.registry import Registry
    providers = set(Registry.builtin_ids('telemetry'))
    return tuple(v for v in vendor_names() if 'telemetry.' + v in providers)


def adapter(vendor, module):
    if vendor not in vendor_names():
        raise ValueError('unknown hardware adapter: ' + str(vendor))
    return importlib.import_module('flagprof.vendors.' + vendor + '.' + module)


@lru_cache(maxsize=1)
def torch_runtimes():
    """Map supported PyTorch device types to optional registration modules."""
    runtimes = {}
    for vendor in vendor_names():
        execution = adapter(vendor, 'execution')
        family = execution.TORCH_DEVICE
        extension = getattr(execution, 'TORCH_EXTENSION', None)
        if runtimes.setdefault(family, extension) != extension:
            raise ValueError('conflicting runtime extensions for ' + family)
    return runtimes


def launch_backends():
    return tuple(dict.fromkeys(name for vendor in vendor_names()
                               for name in adapter(vendor, 'execution').BACKENDS))


def training_backends():
    """Device family to ordered CLI names and process-group specifications."""
    profiles = {'cpu': {'gloo': 'gloo'}}
    for vendor in vendor_names():
        execution = adapter(vendor, 'execution')
        supported = getattr(execution, 'TRAINING_BACKENDS', None)
        if supported:
            family = execution.TORCH_DEVICE
            previous = profiles.setdefault(family, supported)
            if previous != supported or next(iter(previous)) != next(iter(supported)):
                raise ValueError('conflicting training backends for ' + family)
    return profiles


def observation_candidate(device, *, inspect_runtime=False):
    """Identify a registered adapter using evidence for the selected logical device."""
    family, _, index = device.partition(':')
    profiles = {v: adapter(v, 'execution') for v in vendor_names()}
    compatible = {v: p for v, p in profiles.items() if p.TORCH_DEVICE == family}
    if len(compatible) <= 1:
        return next(iter(compatible), None)
    if inspect_runtime:
        import torch
        runtime = getattr(torch, family, None)
        if runtime and runtime.is_available():
            model = runtime.get_device_name(int(index) if index else runtime.current_device()).upper()
            matches = [v for v, p in compatible.items()
                       if any(marker in model for marker in getattr(p, 'MODEL_MARKERS', ()))]
            if matches:
                return matches[0] if len(matches) == 1 else None
    candidates = [v for v, p in compatible.items() if os.environ.get(getattr(p, 'VISIBLE_DEVICES_ENV', ''))]
    if not candidates:
        candidates = [v for v, p in compatible.items() if shutil.which(p.SMI)]
    return candidates[0] if len(candidates) == 1 else None


def launch_backend(vendor, backend):
    profiles = {name: adapter(name, 'execution') for name in vendor_names()}
    if vendor is None:
        candidates = [name for name, profile in profiles.items()
                      if (backend is None or backend in profile.BACKENDS) and shutil.which(profile.SMI)]
        if len(candidates) != 1:
            raise ValueError('select --vendor for this host; detected compatible adapters: ' + str(candidates))
        vendor = candidates[0]
    if vendor not in profiles:
        raise ValueError('unknown --vendor: ' + str(vendor))
    supported = profiles[vendor].BACKENDS
    backend = backend or supported[0]
    if backend not in supported:
        raise ValueError(f'{vendor} supports --comm-backend ' + ', '.join(supported))
    return vendor, backend


@lru_cache(maxsize=None)
def is_kineto(vendor):
    """Trace syntax is shared independently of device identity and qualification."""
    if vendor not in vendor_names():
        raise ValueError('unknown hardware adapter: ' + str(vendor))
    return importlib.import_module('flagprof.vendors.' + vendor).TRACE_FAMILY == 'kineto'
