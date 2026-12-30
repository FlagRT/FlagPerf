# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Lazy vendor registry: device dependencies are imported only inside workers."""
import importlib
import importlib.util

AVAILABLE = ('ascend', 'nvidia', 'cambricon', 'kunlunxin', 'thead', 'biren', 'iluvatar', 'metax')


def get_vendor(name, runtime_profile=None):
    if name not in AVAILABLE:
        raise ValueError(f'unsupported vendor: {name}; available: {", ".join(AVAILABLE)}')
    if runtime_profile is not None:
        profiles = {('kunlunxin', 'p800-xpytorch29'): ('vendors.kunlunxin.p800', None),
                    ('kunlunxin', 'p800-xpytorch29-v3'): ('vendors.kunlunxin.p800', 'p800-xpytorch29-v3'),
                    ('thead', 'torch210-ppu'): ('vendors.thead.adapter', None),
                    ('biren', 'torch280-brn'): ('vendors.biren.adapter', None),
                    ('cambricon', 'torch210-mlu'): ('vendors.cambricon.adapter', None)}
        entry = profiles.get((name, runtime_profile))
        if entry is None:
            raise ValueError(f'unsupported runtime profile for {name}: {runtime_profile}')
        module, profile_arg = entry
        cls = importlib.import_module(module).Adapter
        return cls(runtime_profile=profile_arg) if profile_arg is not None else cls()
    # Keep the original local MLU adapter independent of the opt-in MLU590 stack.
    module = f'vendors.{name}.adapter'
    if name != 'cambricon' and importlib.util.find_spec(module) is not None:
        return importlib.import_module(module).Adapter()
    if name not in ('nvidia','cambricon','kunlunxin','thead','biren','iluvatar','metax'):
        raise ValueError(f'vendor adapter is missing: {module}')
    from vendors.compat import Adapter
    return Adapter(name)


def legacy_reporter(schema_version):
    readers = {1: 'legacy.report_v1'}
    if schema_version not in readers:
        raise ValueError(f'unknown legacy schema: {schema_version}')
    return importlib.import_module(readers[schema_version]).report


def report_metadata(name):
    """Optional offline vocabulary, independent of runtime adapter imports."""
    modules = {'ascend': 'vendors.ascend.report_metrics'}
    module = modules.get(name)
    return importlib.import_module(module) if module else None
