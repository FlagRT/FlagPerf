# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
# Licensed under the Apache License, Version 2.0.
"""Explicit external training profiler. No global probe or optimizer patches."""
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
import os
import socket
import threading
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class schedule:
    """Zero-based [start, stop); warmup precedes every active window."""
    start: int = 0
    stop: int = 1
    warmup: int = 0
    active: Optional[int] = None
    period: Optional[int] = None

    def __post_init__(self):
        for name, value in asdict(self).items():
            if value is None and name in ('period', 'active'):
                continue
            if type(value) is not int or value < 0:
                raise ValueError(name + ' requires a non-negative integer')
        if self.start < self.warmup or self.stop <= self.start:
            raise ValueError('require warmup <= start < stop')
        if self.active is None:
            object.__setattr__(self, 'active', self.stop - self.start)
        if not self.active or (self.period is not None and self.period < self.warmup + self.active):
            raise ValueError('active must be positive; period must fit warmup + active')

    def window(self, index):
        if index < self.start - self.warmup or index >= self.stop:
            return None
        start = self.start
        if self.period:
            start += ((index + self.warmup - start) // self.period) * self.period
        end = min(self.stop, start + self.active)
        if start < end and index < end:
            return start, end
        return None


def _sdk(vendor, plan, options, output):
    import torch
    sdk = torch.profiler
    if vendor == 'ascend':
        import torch_npu
        sdk = torch_npu.profiler
        activities = [sdk.ProfilerActivity.CPU, sdk.ProfilerActivity.NPU]
        ready = sdk.tensorboard_trace_handler(str(output), analyse_flag=True, async_mode=False)
    else:
        if vendor == 'biren':
            from flagprof.vendors.biren.session import _activity_objects
            activities = _activity_objects()
        elif vendor == 'cambricon':
            from flagprof.vendors.cambricon.session import _activity_objects
            activities = _activity_objects()
        elif vendor == 'cpu':
            activities = [sdk.ProfilerActivity.CPU]
        else:
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA-compatible profiler unavailable: ' + vendor)
            activities = [sdk.ProfilerActivity.CPU, sdk.ProfilerActivity.CUDA]

        def ready(profiler):
            profiler.export_chrome_trace(str(output / 'trace.json'))

    timing = {}
    if plan.warmup:
        timing['schedule'] = sdk.schedule(wait=0, warmup=plan.warmup, active=plan.active, repeat=1)
    return sdk.profile(activities=activities, on_trace_ready=ready, **timing, **options)


_DEFAULT = schedule()
_LOCK = threading.Lock()


class profile:
    """Own one SDK session per selected window. Call step once after each update."""
    def __init__(self, *, out, vendor, schedule=_DEFAULT, initial_step=0, enabled=True,
                 record_shapes=False, with_stack=False, profile_memory=False,
                 rank=None, world_size=None, group_id=None):
        self.options = dict(record_shapes=record_shapes, with_stack=with_stack, profile_memory=profile_memory)
        if any(type(v) is not bool for v in [enabled, *self.options.values()]):
            raise ValueError('expected boolean profiler options')
        if type(initial_step) is not int or initial_step < 0 or not isinstance(schedule, type(_DEFAULT)):
            raise ValueError('invalid initial_step or schedule')
        if vendor not in ('cpu', 'nvidia', 'thead', 'kunlunxin', 'ascend', 'biren', 'cambricon'):
            raise ValueError('unknown vendor')
        self.enabled, self.vendor, self.plan = enabled, vendor, schedule
        self.index = initial_step
        self.root = Path(out).absolute()
        self.rank = int(os.getenv('RANK', '0')) if rank is None else rank
        world = int(os.getenv('WORLD_SIZE', '1')) if world_size is None else world_size
        if type(self.rank) is not int or type(world) is not int or not 0 <= self.rank < world:
            raise ValueError('invalid rank/world_size')
        group = group_id or os.getenv('FLAGPROF_GROUP_ID') or os.getenv('TORCHELASTIC_RUN_ID')
        if enabled and world > 1 and group in (None, '', 'none'):
            raise ValueError('pass a shared, unique group_id for all ranks')
        self.path = self.root / ('rank-%d' % self.rank)
        self.meta = dict(schema='training.capture/1', rank=self.rank, world_size=world,
                         vendor=vendor, group_id=group, attempt=os.getenv('TORCHELASTIC_RESTART_COUNT', '0'), schedule=asdict(schedule), initial_step=initial_step,
                         requested=self.options, windows=[], state='running')
        self.session = self.marker = None
        self.open = False

    def _save(self):
        temp = self.path / 'manifest.tmp'
        temp.write_text(json.dumps(self.meta, indent=2), encoding='utf8')
        temp.replace(self.path / 'manifest.json')

    def __enter__(self):
        if not self.enabled:
            return self
        if self.open:
            raise RuntimeError('profile already active')
        from . import attachment
        if attachment() is not None:
            raise RuntimeError('do not nest training profile inside flagprof record or ObservationSession')
        import torch
        if getattr(torch.autograd, '_profiler_enabled', lambda: False)():
            raise RuntimeError('another torch profiler is active')
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if (torch.distributed.get_rank(), torch.distributed.get_world_size()) != (self.rank, self.meta['world_size']):
                raise ValueError('rank/world_size mismatch with torch.distributed')
        if self.vendor != 'cpu':
            if self.vendor == 'cambricon':
                import torch_mlu  # noqa: F401
            elif self.vendor == 'biren':
                import torch_br  # noqa: F401
            elif self.vendor == 'ascend':
                import torch_npu  # noqa: F401
            backend = dict(cambricon='mlu', biren='supa', ascend='npu').get(self.vendor, 'cuda')
            api = getattr(torch, backend)
            index = api.current_device()
            if self.vendor == 'kunlunxin' and (os.getenv('XPU_ENABLE_PROFILER_TRACING') != '1'
                    or os.getenv('XPU_CUPTI_ENABLE_DEVICE') != str(index)):
                raise ValueError('set P800 profiler prerequisites before importing torch')
            props = api.get_device_properties(index) if hasattr(api, 'get_device_properties') else None
            uuid = getattr(props, 'uuid', None)
            self.meta.update(device=index, device_uuid=str(uuid) if uuid else None,
                             host=socket.gethostname())
        if not _LOCK.acquire(blocking=False):
            raise RuntimeError('another training profile is active')
        try:
            self.path.mkdir(parents=True, exist_ok=False)
        except BaseException:
            _LOCK.release()
            raise
        self.meta.update(torch=str(torch.__version__), local_rank=os.getenv('LOCAL_RANK'))
        self.open = True
        try:
            self._save()
            self._begin()
        except BaseException:
            self.__exit__(*__import__('sys').exc_info())
            raise
        return self

    def _begin(self):
        import torch
        window = self.plan.window(self.index)
        if window is None:
            return
        start, end = window
        if self.session is None:
            if self.index != start - self.plan.warmup:
                self.meta['missed_window'] = start
                return
            self.folder = self.path / ('window-%d' % start)
            self.folder.mkdir()
            self.current = dict(start=start, end=end, steps=[], state='recording')
            self.meta['windows'].append(self.current)
            session = _sdk(self.vendor, self.plan, self.options, self.folder)
            session.start()
            self.session = session
            self._save()
        if self.index >= start:
            marker = torch.profiler.record_function('flagprof.update/%d' % self.index)
            marker.__enter__()
            self.marker = marker

    def phase(self, name):
        if self.marker is None:
            return nullcontext()
        import torch
        return torch.profiler.record_function('flagprof.phase/' + name)

    def _finish(self, complete):
        session, self.session = self.session, None
        self.current['state'] = 'exporting'
        session.stop()
        traces = list(self.folder.rglob('trace_view.json' if self.vendor == 'ascend' else 'trace.json'))
        state = 'complete' if complete else 'partial'
        if len(traces) == 1:
            self.current['trace'] = traces[0].relative_to(self.path).as_posix()
        elif complete:
            raise RuntimeError('expected one exported trace in ' + str(self.folder))
        self.current['state'] = state
        self._save()

    def step(self):
        if not self.enabled:
            return
        if not self.open:
            raise RuntimeError('profile is not active')
        if self.marker is not None:
            self.marker.__exit__(None, None, None)
            self.marker = None
            self.current['steps'].append(self.index)
        self.index += 1
        if self.session is not None:
            if self.index == self.current['end']:
                self._finish(True)
            elif self.plan.warmup:
                self.session.step()
        self._begin()

    def __exit__(self, typ, value, tb):
        if not self.open:
            return False
        self.open = False
        self.meta.update(state='failed', next_step=self.index)
        try:
            try:
                if self.marker is not None:
                    self.marker.__exit__(typ, value, tb)
                    self.marker = None
            finally:
                if self.session is not None:
                    self._finish(False)
            if typ is None:
                last = self.plan.start
                if self.plan.period:
                    last += ((self.plan.stop - 1 - last) // self.plan.period) * self.plan.period
                complete = (self.index >= min(self.plan.stop, last + self.plan.active)
                            and self.meta['windows'] and 'missed_window' not in self.meta)
                self.meta['state'] = 'complete' if complete else 'partial'
        except Exception:
            if typ is None:
                raise
            self.meta['cleanup_failed'] = True
        finally:
            _LOCK.release()
            try:
                self._save()
            except Exception:
                if typ is None:
                    raise
        if typ is None:
            from .profile_report import render_rank
            try:
                render_rank(self.path)
            except Exception:
                self.meta['state'] = 'analysis_failed'
                self._save()
                raise
        return False
