# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Cambricon MLU590 Operation adapter for the torch_mlu PrivateUse1 (mlu) backend."""
import hashlib
import json
import os
from pathlib import Path
import sys

from vendors.compat import Adapter as CompatAdapter

PROFILE = Path(__file__).parent / 'profiles/torch210-mlu.json'
IDENTITY_FIELDS = ('vendor_runtime', 'packages', 'case_sha256', 'input_sha256', 'task_sha256',
                   'registration', 'runtime_config', 'device', 'input_devices')


def task_digest(task):
    payload = json.dumps(task, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


class Adapter(CompatAdapter):
    name = 'cambricon'
    strict_worker_lifecycle = True
    postflight_after_preflight = True
    supports_shared_device = True
    requires_candidate_runtime_authorization = True

    def __init__(self):
        super().__init__('cambricon')
        self.lock = json.loads(PROFILE.read_text())
        self.host_session = None
        self.device = None

    def default_image(self):
        return self.lock['image']

    def validate_options(self, args, devices):
        if any(d not in self.lock['expected_device_ids'] for d in devices):
            raise ValueError('Cambricon device IDs must be unique and in 0..7')
        requested = getattr(args, 'runtime_profile', '<absent>')
        # The run CLI defines --runtime-profile (reject bare/unknown values);
        # diagnose/replay args carry no such attribute at all -- the adapter
        # was already selected from the source task's recorded profile.
        if 'runtime_profile' in vars(args) and requested != self.lock['runtime_profile']:
            raise ValueError('Cambricon requires --runtime-profile torch210-mlu; the bare vendor entry has no locked stack')
        if args.allow_privileged_root or args.container_device or args.mount:
            raise ValueError('Cambricon uses managed device mappings; privileged/additional mappings are unsupported')

    def runtime_identity(self, image, info):
        if info.get('Id') != self.lock['image_id'] or info.get('Architecture') != 'amd64':
            raise ValueError('Cambricon image ID differs from runtime profile')
        return {'runtime_profile': self.lock['runtime_profile'], 'image': image, 'image_id': info['Id'],
                'validated': False, 'validation': 'candidate runtime identity recorded; Operation is not promoted',
                'hardware_model': self.lock['hardware_model'], 'execution_status': 'candidate-runtime'}

    def task_metadata(self, args, device):
        return {'runtime_config': {'runtime_profile': self.lock['runtime_profile'],
                                   'profile_sha256': hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
                                   'execution': args.execution,
                                   'sharing_policy': 'shared-authorized' if args.allow_shared_device else 'exclusive-required',
                                   'performance_qualification': 'partial-shared-host' if args.allow_shared_device else 'exclusive-host-required'},
                'device_binding': {'status': 'pending-host-observation' if args.execution == 'docker' else 'externally-managed',
                                   'requested_id': device}}

    def ensure_execution_ready(self):
        if not PROFILE.is_file():
            raise RuntimeError('Cambricon runtime profile is missing')

    def bootstrap(self, device_id):
        import torch_mlu  # noqa: F401  (registers the PrivateUse1 mlu backend)
        import torch
        if not torch.mlu.is_available():
            raise RuntimeError('Cambricon mlu backend unavailable')
        if not 0 <= device_id < torch.mlu.device_count():
            raise RuntimeError('Cambricon local device outside visible range')
        torch.mlu.set_device(device_id)
        self.api = torch.mlu
        self.device = torch.device('mlu:%d' % device_id)
        torch.backends.mlu.matmul.allow_tf32 = False
        torch.backends.cnnl.allow_tf32 = False
        return self.device

    def bootstrap_task(self, task):
        device = self.bootstrap(task['worker_device'])
        if task['runtime_config']['execution'] == 'docker':
            if torch_device_count() != 1:
                raise RuntimeError('Cambricon Docker selection must expose exactly one visible device')
            expected = task.get('device_binding', {}).get('uuid')
            observed = normalize_uuid(self._observed_uuid())
            if not expected or normalize_uuid(expected) != observed:
                raise RuntimeError('Cambricon framework UUID differs from host selected device')
            self.framework_observation = {'framework_logical_id': 0, 'uuid': observed,
                                          'host_physical_id': task['device_id']}
        else:
            self.framework_observation = {'framework_logical_id': task['worker_device'],
                                          'uuid': normalize_uuid(self._observed_uuid())}
        return device

    def _observed_uuid(self):
        """torch.mlu exposes device_properties(N).uuid directly; it equals the
        cnmon UUID of host card N (day-1 allocation attribution), so the join
        needs no vendor management library."""
        count = self.api.device_count()
        uuids = [str(self.api.get_device_properties(i).uuid).strip() for i in range(count)]
        if len(set(uuids)) != len(uuids):
            raise RuntimeError('torch.mlu returned duplicate UUIDs')
        index = self.device.index or 0
        if not 0 <= index < count:
            raise RuntimeError('mlu ordinal outside the visible device set')
        return uuids[index]

    def identity(self):
        import torch
        record_path = os.environ.get('CAMBRICON_OPERATION_BOOTSTRAP_RECORD')
        record = json.loads(Path(record_path).read_text()) if record_path else {}
        return {'vendor': 'cambricon', 'chip': 'MLU590', 'runtime_profile': self.lock['runtime_profile'],
                'device': str(self.device), 'device_name': torch.mlu.get_device_name(self.device),
                'framework_observation': self.framework_observation,
                'torch': torch.__version__, 'privateuse1_backend': 'mlu',
                'cuda_compatibility_mode': False,
                **{k: record.get(k) for k in ('executable', 'profile_sha256', 'packages')},
                'fp32_matmul_allow_tf32': torch.backends.mlu.matmul.allow_tf32,
                'hardware_validation': 'device/backend identity observed; runtime remains candidate'}

    def synchronize(self):
        self.api.synchronize(self.device)

    def memory_stats(self):
        # mlu mirrors the CUDA allocator stat names (allocated_bytes.all.*,
        # reserved_bytes.all.*); the runtime memory_window protocol keys on
        # the flattened names.
        raw = self.api.memory_stats(self.device.index)
        record = {}
        for kind in ('allocated', 'reserved'):
            if f'{kind}_bytes.all.current' in raw:
                record[f'{kind}_bytes'] = raw[f'{kind}_bytes.all.current']
            if f'{kind}_bytes.all.peak' in raw:
                record[f'peak_{kind}_bytes'] = raw[f'{kind}_bytes.all.peak']
        record['available_keys'] = sorted(raw.keys())
        return record

    def reset_peak_memory_stats(self):
        self.api.reset_peak_memory_stats(self.device)

    def kernel_time(self, fn, cfg):
        return None

    def environment(self, device, mode='probe', local=False):
        cpu = mode in ('reference', 'reference-check', 'diagnose')
        env = {'DO_NOT_TRACK': '1', 'TORCH_DEVICE_BACKEND_AUTOLOAD': '0', 'USE_FLAGGEMS': '0',
               'CAMBRICON_OPERATION_EXECUTION': 'local' if local else 'docker'}
        if cpu:
            env['MLU_VISIBLE_DEVICES'] = ''
        elif not local:
            # Exactly one card is mounted into the worker container; the vendor
            # visibility filter keeps the ordinal space at that single device
            # (mask values index the mounted enumeration: MLU_VISIBLE_DEVICES=0
            # with one mounted node gives device_count 1; '' gives 0 — probed
            # 2026-12-14).
            env['MLU_VISIBLE_DEVICES'] = '0'
        return env

    worker_environment = environment

    def worker_command(self, local=False):
        # The locked image's Python with torch/torch_mlu is the venv interpreter
        # at /torch/venv3/pytorch/bin/python3 (the system /usr/bin/python3 has
        # no torch — probed 2026-12-14); the image ENV already carries the
        # NeuWare library path, so no vendor env script is sourced.
        # The trailing 'bash' binds bash's $0 so "$@" receives the worker
        # entry and its arguments appended by the launcher.
        interpreter = sys.executable if local else '/torch/venv3/pytorch/bin/python3'
        return ['/bin/bash', '-c',
                'exec ' + interpreter + ' -B -S -X faulthandler "$@"', 'bash']

    worker_entry = 'vendors/cambricon/bootstrap.py'

    def cpu_docker_options(self, args):
        # CPU autograd can query the compiled-in device backend. Deny the
        # SDK's attempt to create device nodes as well as any device mapping.
        if self.host_session is None:
            raise RuntimeError('Cambricon CPU worker requires locked host session')
        return self.host_session.recovery_labels() + ['--cap-drop=ALL', '--security-opt=no-new-privileges']

    def docker_options(self, device, args):
        if self.host_session is None:
            raise RuntimeError('Cambricon Docker mapping requires locked host session')
        binding = self.host_session.binding(device)
        node = binding['host_device_node']
        # --network=none is added by the shared worker launcher; do not repeat it.
        return self.host_session.recovery_labels() + [
                '--device', node + ':' + node + ':rwm', '--device', '/dev/cambricon_ctl:/dev/cambricon_ctl:rwm',
                '--device', '/dev/cambricon_gdr:/dev/cambricon_gdr:rwm',
                '--ipc=private', '--shm-size=16g', '--cap-drop=ALL', '--security-opt=no-new-privileges',
                '--pids-limit=512']

    def create_lease(self, root, devices, run_id, allow_shared=False):
        from .host import HostSession
        self.host_session = HostSession(root, devices, run_id, self.lock, allow_shared=allow_shared)
        return self.host_session.prepare_lease()

    def preflight(self, root, devices, label='preflight'):
        if self.host_session is None:
            raise RuntimeError('Cambricon host session is missing')
        return self.host_session.preflight(label)

    def cleanup_worker(self, worker, run_id):
        from .host import cleanup_worker
        return cleanup_worker(worker, run_id)

    def cleanup_process(self, proc):
        from .host import cleanup_process
        return cleanup_process(proc)

    def bind_tasks(self, tasks, host):
        for task in tasks:
            binding = self.host_session.binding(task['device_id'])
            task['device_binding'] = {**binding, 'status': 'host-observed; worker UUID check applies'}
            task['runtime_config'] = {**task['runtime_config'], 'physical_uuid': binding['uuid'],
                                      'pci_bdf': binding['pci_bdf'], 'device_minor': binding['device_minor']}
            task['worker_device'] = 0

    def diagnose(self, error, root=None):
        text = error + '\n' + (''.join(p.read_text(errors='replace') for p in root.glob('*.log')) if root else '')
        if 'flag_gems' in text and any(x in text for x in ('No module named', 'ModuleNotFoundError')):
            return 'dependency-blocked: FlagGems is not provided by this candidate image; nativetorch results are unaffected; original traceback retained'
        if 'mlu' in text.lower() and any(x in text.lower() for x in ('cnnl', 'cnrt', 'cncl', 'segmentation', 'core dumped', 'abort')):
            return 'runtime-blocked: torch_mlu/NeuWare failure signature; root cause not established; original traceback retained'
        return None

    def route(self, probe, log):
        from .routing import route
        return route(probe, log)

    def route_observer(self, task, backward):
        from .routing import Observer
        return Observer(task, backward)

    def probe_window(self, root, observer, name):
        from .dispatch import capture
        return capture(root, self, observer, name)

    def profile_target(self, root, task, call):
        from .profiling import target_window
        target_window(self, root, task, call)

    def collect_profile(self, root, task):
        from .profiling import collect
        collect(root, task)

    def isolate_workers(self, task, mode):
        return False  # no Asight-equivalent counter tool owns device contexts here

    def measurement_fallback(self, log):
        return False

    def check_cpu_construction(self, tensors_values, fn):
        import torch
        values = list(tensors_values)
        if isinstance(fn, torch.nn.Module):
            values += list(fn.parameters()) + list(fn.buffers())
        if any(t.device.type != 'cpu' for t in values):
            raise RuntimeError('Cambricon case construction moved tensors off CPU before explicit transfer')

    def verify_execution_payload(self, root, bundle, inputs, fn, phase):
        from .execution import verify_payload
        verify_payload(root, self, bundle, inputs, fn, phase)

    def worker_identity(self, task, gems_enabled):
        if (task['oplib'] == 'flaggems') != gems_enabled:
            raise RuntimeError('explicit FlagGems registration does not match Cambricon worker path')
        return {'task_sha256': task_digest(task),
                'registration': {'oplib': task['oplib'], 'public_enable_called': gems_enabled,
                                 'automatic_gems': 'disabled', 'flaggems_available': False},
                'runtime_config': task['runtime_config']}

    def task_identity(self, task):
        root = Path(__file__).resolve().parents[2] / 'benchmarks' / task['case']
        task['runtime_config'].update({name: hashlib.sha256((root / filename).read_bytes()).hexdigest()
                                       for name, filename in (('case_source_sha256', 'main.py'),
                                                              ('case_defaults_sha256', 'case_config.yaml'))})

    def prepare_replay(self, task, args):
        task.update(self.task_metadata(args, task['device_id']))
        self.task_identity(task)

    def audit_phase(self, root, phase):
        import torch
        record_path = Path(os.environ.get('CAMBRICON_OPERATION_BOOTSTRAP_RECORD', ''))
        record = json.loads(record_path.read_text()) if record_path.is_file() else {}
        cpu = phase in ('reference', 'diagnose', 'reference-check')
        imported = any(n == 'flag_gems' or n.startswith('flag_gems.') for n in sys.modules)
        # CPU phases never import torch_mlu, so the mlu attribute may not
        # exist at all; a missing attribute is trivially uninitialized.
        mlu = getattr(torch, 'mlu', None)
        mlu_initialized = bool(mlu.is_initialized()) if mlu is not None else False
        if cpu and (mlu_initialized or imported):
            raise RuntimeError('Cambricon CPU phase imported FlagGems or initialized the mlu backend')
        if cpu and os.environ.get('CAMBRICON_OPERATION_EXECUTION') == 'docker' and list(Path('/dev').glob('cambricon*')):
            raise RuntimeError('Cambricon CPU container unexpectedly has accelerator device mappings')
        from runtime.evidence import write
        write(root / (phase + '-bootstrap.json'), {**record, 'mlu_initialized': mlu_initialized,
                                                   'cpu_backend_imported': imported if cpu else None})

    def qualify_result(self, item, probe):
        measured = item.get('measurement', {})
        mismatches = [key for key in IDENTITY_FIELDS if key not in probe or key not in measured or probe[key] != measured[key]]
        item['phase_consistency'] = {'status': 'failed' if mismatches else 'passed', 'mismatches': mismatches}
        if mismatches:
            item.update(status='failed', failure_stage='phase-consistency', diagnosis='probe/measure identity differs')
        shared = item['runtime_config']['sharing_policy'] == 'shared-authorized'
        local = item['runtime_config']['execution'] == 'local'
        validated = self.lock.get('validated') is True and self.lock.get('release_stage') == 'validated'
        qualified = validated and not (shared or local) and item.get('status') == 'passed'
        item['performance_qualification'] = {
            'status': 'passed' if qualified else 'partial' if validated else 'not-qualified',
            'scope': 'shared-authorized' if shared else 'externally managed local device' if local else 'host exclusivity checked',
            'reason': 'candidate runtime' if not validated else None if qualified else
                      'independent exclusive device and complete routing evidence required'}
        if (shared or local) and item.get('status') == 'passed':
            item.update(status='partial', failure_stage='performance-qualification',
                        diagnosis='shared device explicitly authorized; no exclusive performance qualification' if shared else
                                  'local host reservation is externally managed; no host exclusivity proof')

    def supplementary_gate(self, item, phase):
        if (phase in ('memory', 'profiling') and item.get('status') == 'partial'
                and item.get('correctness', {}).get('status') == 'passed'
                and item.get('measurement', {}).get('correctness', {}).get('status') == 'passed'
                and item.get('phase_consistency', {}).get('status') == 'passed'
                and item.get('routing', {}).get('status') in ('passed', 'partial')
                and item.get('measurement_fallback_observed') is False
                and not item.get('routing', {}).get('target_cpu_fallback')
                and not any(item.get(k) for k in ('error', 'cleanup_error', 'postflight_error'))):
            return {'allowed': True, 'scope': 'diagnostic-only',
                    'reason': 'correctness and phase identity passed; original route/performance status is retained'}
        return {'allowed': False, 'scope': None, 'reason': 'requires passed correctness and phase identity'}

    def qualify_supplement(self, item, phase):
        if phase != 'memory':
            return
        record, measured = item[phase], item['measurement']
        mismatches = [k for k in IDENTITY_FIELDS if k not in record or k not in measured or record[k] != measured[k]]
        record['phase_consistency'] = {'status': 'failed' if mismatches else 'passed', 'mismatches': mismatches}
        if mismatches:
            record.update(status='partial', reason='memory/measure identity differs')
            for key in list(record):
                if key.endswith('_bytes'):
                    record.pop(key)

    def snapshot_paths(self):
        repo = Path(__file__).resolve().parents[3]
        return [repo / 'base/vendors/cambricon/torch210_mlu_candidate/image-manifest.json',
                repo / 'base/vendors/cambricon/torch210_mlu_candidate/stack.lock.yaml',
                *[repo / path for path in ('base/executors/common.py', 'base/executors/lifecycle.py',
                  'base/vendors/cambricon/provider.py', 'base/vendors/cambricon/preflight.py',
                  'base/vendors/cambricon/container_probe.py', 'base/vendors/cambricon/recovery.py',
                  'base/vendors/cambricon/cnmon.py', 'base/vendors/cambricon/runtime.py',
                  'base/vendors/protocol.py',
                  'base/vendors/registry.py', 'base/monitoring/cambricon_usage.py')]]


def normalize_uuid(value):
    return str(value).strip().lower()


def torch_device_count():
    import torch
    return torch.mlu.device_count()
