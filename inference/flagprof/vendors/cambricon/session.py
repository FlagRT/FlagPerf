# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Cambricon profiler session over torch.profiler; real device kernel rows exist.

torch_mlu 1.32.2 emits genuine kineto kernel rows for PrivateUse1 (cat='kernel'
with MLU kernel names, plus privateuse1_runtime and ac2g links — probed
2026-12-14 on HWJ_0), so the capture records honest device-side evidence.
The session identity sources the hardware model and the per-card UUID from
torch.mlu public APIs; the UUID equals the cnmon UUID of host card N.
"""
from collections.abc import Callable, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from flagprof.vendors.nvidia.session import NvidiaProfiler
from flagprof.vendors.nvidia.session import requested_configuration
from flagprof.vendors.session import validate_chrome
from flagprof.vendors.nvidia.format import Taxonomy

ACTIVITIES = ('CPU', 'PRIVATEUSE1')


def _activity_objects():
    import torch
    objects = [torch.profiler.ProfilerActivity.CPU]
    private = getattr(torch.profiler.ProfilerActivity, 'PrivateUse1', None)
    if private is not None:
        objects.append(private)
    return objects


class CambriconProfiler(NvidiaProfiler):
    activity_source = 'privateuse1'

    def identity(self, config):
        import torch
        self._requested = requested_configuration(config, list(ACTIVITIES))
        model = 'MLU590-M9'
        try:
            import torch_mlu  # noqa: F401  (backend rename must precede device parse)
            model = torch.mlu.get_device_name(torch.mlu.current_device())
        except Exception as error:
            model = f'MLU590-M9 (backend unavailable: {type(error).__name__})'
        return dict(hardware=dict(model=model, logical_device=torch.mlu.current_device()
                                  if hasattr(torch, 'mlu') else config.__dict__.get('device'),
                                  source='torch.mlu public device API', additional=self.hardware_identity),
                    collector=dict(name='torch.profiler', version=torch.__version__,
                                   supti='present' if Path('/usr/local/cambriconmlu').exists() else 'absent',
                                   python=__import__('platform').python_version(),
                                   activities=list(ACTIVITIES),
                                   requested_configuration=self._requested),
                    collector_prerequisites=[],
                    private_detection_symbols=['torch.autograd.profiler._is_profiler_enabled'])

    def create(self, config, on_ready: Callable[[Any], None]):
        import torch
        self._requested = requested_configuration(config, list(ACTIVITIES))
        return torch.profiler.profile(activities=_activity_objects(),
            schedule=torch.profiler.schedule(wait=0, warmup=0, active=config.active, repeat=config.windows),
            record_shapes=config.record_shapes, with_stack=config.with_stack,
            profile_memory=config.profile_memory, with_flops=config.with_flops,
            with_modules=config.with_modules, on_trace_ready=on_ready)

    def create_final(self, config, path, on_ready):
        import torch
        return torch.profiler.profile(activities=_activity_objects(),
            **{k: getattr(config, k) for k in ('record_shapes', 'with_stack', 'profile_memory',
                                               'with_flops', 'with_modules')})

    def validate(self, path: Path) -> dict:
        taxonomy = Taxonomy()
        result = validate_chrome(path, 'trace.json',
                                 lambda e, p: e.get('ph') == 'X' and e.get('cat') in taxonomy.contract['roles']['device_categories'])
        device_rows = sum(1 for e, _ in [(e, p) for e, p in []])  # computed below from the file
        import json
        try:
            document = json.loads((path / 'trace.json').read_text(encoding='utf-8'))
            events = document.get('traceEvents', [])
            device_rows = sum(1 for e in events if e.get('ph') == 'X'
                              and e.get('cat') in taxonomy.contract['roles']['device_categories'])
        except Exception:
            device_rows = None
        result['configuration'] = dict(
            requested=dict(status='available', values=self._requested,
                           source='explicit profiler API arguments') if self._requested is not None
                   else dict(status='unknown', reason='request not observed'),
            actual=dict(status='available',
                        values=dict(device_event_rows=device_rows),
                        source='chrome trace census'),
            comparison=dict(status='unavailable', mismatches=[]))
        if device_rows == 0:
            result['capture_limitation'] = dict(
                status='device events unavailable',
                reason='torch-br emits no kineto device kernel events for PrivateUse1 '
                       '(CPU op and ac2g flow rows only); device-side evidence stays '
                       'unavailable on this build')
        return result

