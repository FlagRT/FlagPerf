# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Own a Writer and official session; importing remains a separate process."""
import os
import atexit
from pathlib import Path
import threading
import uuid
import weakref
from .context import Context
from .registry import Registry
from .store._online_writer import online_writer
from .store.manifest import atomic_json, proc_key
from .vendors.session import ProfilerSession, SessionConfig

_handles = []
_lock = threading.RLock()


def _fork():
    global _handles, _lock
    _handles = []
    _lock = threading.RLock()


os.register_at_fork(after_in_child=_fork)


def current_attachment():
    with _lock:
        live = [ref() for ref in _handles if ref() is not None and ref().pid == os.getpid() and not ref().closed]
        return live[-1] if live else None


def startup_error(state):
    component_error = state.get('component', {}).get('error')
    errors = [*state.get('collector_errors', []), *state.get('errors', [])]
    return component_error or '; '.join(dict.fromkeys(errors)) or state['status']


def configuration(preset='perf', **options):
    from .probes.config import resolve
    options, _ = resolve(preset, options)
    values = dict(with_stack=preset == 'modules', with_modules=preset == 'modules')
    values.update(options)
    return SessionConfig(**values)


class Attachment:
    def __init__(self, run, vendor, *, preset='perf', config=None, registry=None, rank=0,
                 node_index=None, identity=None, backend_options=None, log_reader=None, capture_mode='final',
                 group_id=None, monitor_parent=None, _compiler_store=None):
        registry = registry or Registry()
        descriptor = registry.describe(vendor)
        if descriptor['kind'] != 'vendor':
            raise ValueError('attachment requires a vendor')
        if capture_mode not in ('final','windowed'):raise ValueError('unknown capture mode')
        if capture_mode=='final' and set(config or {}) & {'active','windows','log_files','invalid_policy'}:
            raise ValueError('window settings require capture_mode=windowed')
        self.rank = rank
        self.capture_mode=capture_mode
        from .probes.config import resolve
        session_options, probe_options = resolve(preset, config, capture_mode=capture_mode)
        from .devices import validate_target_device
        self.target_device = probe_options.get('target_device')
        validate_target_device(self.target_device, descriptor['format_vendor'])
        self.device_lock = threading.RLock()
        from .components.compiler import select
        select(probe_options, cache_root=_compiler_store or Path(run).parent, target=vendor)
        official = preset in ('perf', 'modules')
        config = configuration(preset, **session_options)
        self.pid = os.getpid()
        self.closed = False
        self.errors = []
        self.writer = self.context = self.session = None
        self.probe_manager = None
        self.diagnostic = None
        self.run = Path(run).resolve()
        self.id = uuid.uuid4().hex
        self.path = self.run/'attachments'/self.id
        self.capture = self.run/'capture-staging'/self.id
        self.monitor_enabled = probe_options.get('monitor') == 'on'
        self.monitor_reference = self.run/'monitor-ref.json'
        self.monitor_parent = monitor_parent or os.environ.get('FLAGPROF_MONITOR_REFERENCE')
        self.state = dict(id=self.id, process=proc_key(), vendor=vendor, format_vendor=descriptor['format_vendor'],
                          preset=preset, capture_relative=str(self.capture.relative_to(self.run)),
                          capture_mode=capture_mode,status='starting',
                          capabilities=dict(enabled=['official_session', 'writer', 'explicit_context'],
                              unavailable=['module_probe', 'dispatch_probe', 'route_probe', 'compile_probe', 'eager_module_tree']),
                          import_status='pending_owner_exit')
        if group_id is not None:
            self.state['group_id'] = group_id
        # Writer duplicate-run guard errors remain explicit, before any SDK action.
        # Normal atexit follows concurrent.futures shutdown. No deferred
        # compression jobs may be submitted then; offline import can compress.
        self.state['writer_configuration'] = dict(compress=False, reason='safe ordinary atexit handoff')
        self.state['writer_mode'] = 'process_proxy'
        def handshake(writer):
            self.state['writer_proxy'] = writer.registration()
            self._save()
        try:
            self.writer = online_writer(self.run, rank=rank, node_index=node_index,
                                        attachment_dir=self.path, handshake_callback=handshake)
            self.context = Context(self.writer)
            self._monitor_bind()
        except Exception as error:
            self.state.update(status='failed', writer_failure=dict(reason='startup_failed:'+repr(error), ts=__import__('time').monotonic_ns()))
            self.errors.append('writer startup: '+repr(error))
            self._save()
            raise
        try:
            backend_options=dict(backend_options or {})
            from .vendors import adapter
            profile = adapter(descriptor['format_vendor'], 'session')
            if official:
                if capture_mode == 'final':
                    backend_options = {**getattr(profile, 'FINAL_OPTIONS', {}), **backend_options}
                backend, implementation = registry.create(vendor, **backend_options)
                self.state['descriptor'] = implementation
                from .vendors.final_session import FinalSession
                self.session = (FinalSession if capture_mode=='final' else ProfilerSession)(backend, self.capture, config, identity=identity, log_reader=log_reader)
                if capture_mode=='final':self.session.meta['source_run_id']=self.writer.run_id
                self.state['status'] = 'running' if self.session.start() else 'failed'
            else:
                identify = getattr(profile, 'hardware_identity', None)
                if identify:
                    self.state['hardware_identity'] = identify()
                self.state.update(status='running', collector_status='not_requested', capture_status='not_requested')
                self.state['capabilities']['enabled'].remove('official_session')
            from .probes.manager import ProbeManager
            self.probe_manager = ProbeManager(self.context, probe_options, self.state, official=official,state_callback=self._save)
            self.probe_manager.install()
            if self.target_device is not None:
                self._register_device(self.target_device, declared=True)
            if probe_options.get('diagnose') == 'on':
                from .probes.diagnostic import DiagnosticProbe
                self.diagnostic = DiagnosticProbe(self)
                self.context.diagnostic = self.diagnostic
                try:
                    self.diagnostic.start()
                except Exception as error:
                    self.state['diagnostic_status']='startup_unavailable:'+type(error).__name__
                    self.diagnostic.emit('gap',reason='probe_startup_failed')
                    self.diagnostic.close()
                    self.context.diagnostic = self.diagnostic = None
            self.state['capabilities']['unavailable'] = [name+'_probe' for name, value in self.state['probes'].items() if value['status']=='unavailable']
            self.state['capabilities']['enabled'].extend(name+'_probe' for name, value in self.state['probes'].items() if value['status']=='available')
            self._save()
            if self.state['status'] == 'failed':
                self.close()
        except Exception as error:
            self.errors.append(type(error).__name__ + ': ' + str(error))
            self.state['status'] = 'failed'
            self.close()
        if not self.closed:
            atexit.register(self._exit_close)
            with _lock:
                _handles[:] = [ref for ref in _handles if ref() is not None and not ref().closed]
                _handles.append(weakref.ref(self))

    def _monitor_bind(self, devices=None, finish=False):
        if not self.monitor_enabled:
            return
        try:
            from .monitor.reference import relocate, bind
            if not self.monitor_reference.exists() and self.monitor_parent:
                relocate(self.monitor_parent, self.monitor_reference)
            if self.monitor_reference.exists():
                bind(self.monitor_reference, worker=proc_key(), devices=devices, finish=finish)
                if devices:
                    from .monitor.reference import resolve_reference
                    resolved, monitor, _ = resolve_reference(self.monitor_reference)
                    if monitor is not None:
                        bind(self.monitor_reference, monitor=monitor)
                if self.monitor_parent and devices is not None:
                    parent = Path(self.monitor_parent)
                    # A record capture has one target; launch's shared reference
                    # is owned by its parent, with per-rank identities in refs.
                    if parent.parent.name.startswith('capture-') or parent.parent == self.run:
                        bind(parent, worker=proc_key(), devices=devices)
        except (OSError, ValueError) as error:
            self.state.setdefault('monitor_errors', []).append(str(error))

    def register_device(self, device):
        if not self.monitor_enabled:
            return
        with self.device_lock:
            self._register_device(device, declared=False)

    def _register_device(self, device, *, declared):
        previous = self.state.get('device_identity', {})
        if previous.get('status') == 'conflict':
            return
        logical = str(device)
        try:
            from importlib import import_module
            provider = import_module('flagprof.vendors.'+self.state['format_vendor']+'.execution')
            family = device.split(':', 1)[0] if isinstance(device, str) else getattr(device, 'type', None)
            if family and family != provider.TORCH_DEVICE:
                raise ValueError('expected a '+provider.TORCH_DEVICE+' device')
            from .monitor.compat import device_identity
            identity = provider.physical_identity(device)
            identity.setdefault('status', 'available')
            identity = device_identity(identity)
            identity.update(rank=self.rank, logical_device=logical)
        except Exception as error:
            identity = dict(rank=self.rank, logical_device=logical, status='unknown', reason=str(error))
        identity['source'] = 'declaration' if declared else 'registration'
        if self.target_device is not None:
            identity['declared_device'] = self.target_device
            if declared or logical == self.target_device and identity.get('entity'):
                identity['declared_entity'] = identity.get('entity')
            else:
                identity['declared_entity'] = previous.get('declared_entity')
            expected = previous.get('declared_entity')
            if not declared and expected and identity.get('entity') and expected != identity['entity']:
                identity.update(status='conflict', declared_entity=expected,
                                reason='registered device differs from declared physical device')
            elif not declared and not expected and logical != self.target_device:
                identity.update(status='unknown', reason='declared physical device could not be confirmed')
        self.state['device_identity'] = identity
        self._monitor_bind([identity])
        self._save()

    def allocator_boundary(self, boundary):
        if not self.monitor_enabled:
            return
        from .telemetry.contract import raw_clock
        start = raw_clock()
        observed = False
        values = {'allocated_bytes': None, 'reserved_bytes': None}
        detail = dict(boundary=boundary, observed=False)
        try:
            identity = self.state.get('device_identity', {})
            if identity.get('status') != 'available':
                raise ValueError('device identity unavailable')
            from importlib import import_module
            provider = import_module('flagprof.vendors.'+self.state['format_vendor']+'.execution')
            values = provider.allocator_memory(identity['logical_device'])
            observed = True
        except Exception as error:
            detail['reason'] = str(error)
        detail['observed'] = observed
        self.writer.emit(dict(t='counter', src='framework', dev=self.state.get('device_identity',{}).get('logical_device','unknown'),
            ts=start, dur=raw_clock()-start, values=values,
            miss={} if observed else {k:'read_error' for k in values},
            ext=dict(producer='span_boundary',telemetry=dict(detail,entity=self.state.get('device_identity',{}).get('entity')))))
        self.state['allocator_probe'] = dict(status='available' if observed else 'unavailable', boundary=boundary)

    def _save(self):
        self.path.mkdir(parents=True, exist_ok=True)
        self.state['errors'] = list(self.errors) + (self.probe_manager.errors if self.probe_manager else [])
        if self.probe_manager:
            probes=self.state.get('probes',{})
            self.state['capabilities']['enabled']=[v for v in self.state['capabilities']['enabled'] if not v.endswith('_probe')]+[name+'_probe' for name,value in probes.items() if value['status']=='available']
            self.state['capabilities']['unavailable']=[name+'_probe' for name,value in probes.items() if value['status']=='unavailable']
        if self.writer:
            failure = self.writer.metrics().get('writer_failure')
            if failure:
                self.state['writer_failure'] = dict(reason=failure, ts=__import__('time').monotonic_ns())
        if self.session:
            self.state['collector_status'] = self.session.status
            self.state['collector_errors'] = list(self.session.errors)
        atomic_json(self.path/'state.json', self.state)

    def step(self):
        if self.pid != os.getpid() or self.closed:
            return False
        if self.session is None:
            return True
        result = self.session.step()
        if self.session.status == 'failed' or self.writer.metrics().get('writer_failure'):
            self.state['status'] = 'failed'
            self._save()
        return result

    def _exit_close(self):
        # Plain atexit cannot distinguish normal exit from an unhandled error.
        return self.close(normal=None,returncode=None)

    def close(self,*,normal=True,returncode=0):
        if self.pid != os.getpid():
            return dict(status='foreign_process')
        if self.closed:
            return self.state
        if self.diagnostic:
            self.diagnostic.close()
        self._monitor_bind(finish=True)
        self.closed = True
        atexit.unregister(self._exit_close)
        try:
            if self.probe_manager:
                self.probe_manager.close()
            if self.session:
                if self.capture_mode=='final':self.session.close(normal=normal,returncode=returncode)
                else:self.session.close()
        except Exception as error:
            self.errors.append('session close: ' + repr(error))
        finally:
            if self.context:
                self.context.close()
            if self.writer:
                try:
                    self.writer.close()
                    self.errors.extend(self.writer.errors)
                except Exception as error:
                    self.errors.append('writer close: ' + repr(error))
            self.state['status'] = ('closed' if (self.session and self.session.status == 'closed' or self.state.get('capture_status')=='not_requested')
                                    and not self.errors else 'failed' if self.errors or
                                    not self.session or self.session.status == 'failed' else 'partial')
            try:
                self._save()
            except OSError as error:
                self.errors.append('state save: ' + repr(error))
        return self.state

    def register_model(self, model):
        if self.pid != os.getpid() or self.closed:
            raise RuntimeError('attachment closed or inherited across fork')
        if self.probe_manager:
            self.probe_manager.register_model(model)
            self._save()
        return model

    def bind_tensor_inputs(self, sample_ids, inputs, *, identity=None, model_name=None):
        if identity is not None:
            self.state['oracle_identity'] = dict(identity, boundaries=self.state.get('tensor_boundaries',[]))
            if model_name:
                self.state['model_name'] = str(model_name)
            else:
                self.state.pop('model_name', None)
            self._save()
        if self.probe_manager and self.probe_manager.tensor:
            self.probe_manager.tensor.bind(sample_ids, inputs)

    def bind_generation_step(self, sample_ids, inputs, step):
        """Bind a complete model advance to its sample IDs and step span."""
        self.context.probe_state()['generation'] = dict(step)
        self.bind_tensor_inputs(sample_ids, inputs)

    def record_tensor(self, boundary, tensor, *, step=None):
        if self.probe_manager and self.probe_manager.tensor:
            probe=self.probe_manager.tensor
            probe.safe(probe.capture, '<root>', boundary, tensor,
                       **(dict(counts=[step]*len(probe.samples)) if step is not None else {}))

    def __enter__(self):
        selected=self.state.get('effective_config',{})
        if self.state['status']!='running' and (selected.get('flagtree') is not None or selected.get('flaggems')=='on'):
            raise RuntimeError('selected component attachment did not start: '+str(self.state.get('errors',[])))
        return self
    def __exit__(self, *exc):
        if self.diagnostic and exc[1] is not None:
            self.diagnostic.exception(exc[1])
        normal=exc[0] is None or (exc[0] is SystemExit and exc[1].code in (None,0))
        self.close(normal=normal,returncode=0 if normal else 1)


def attach(run, vendor, **options):
    return Attachment(run, vendor, **options)
