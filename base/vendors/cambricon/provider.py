# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Cambricon MLU590 host policy and the explicit two-phase runtime binding contract.

Physical selections preserve request order for rank assignment. The native
MLU runtime enumerates mounted device nodes by increasing minor number.
Validate that order against the observed UUIDs before assigning ordinals.
"""
from pathlib import Path

from base.vendors.protocol import ConfigurationError, DeviceBinding, runtime_root
from base.vendors.cambricon import runtime

CONTROL_NODE = '/dev/cambricon_ctl'
# CNCL builds its MLU_LINK rings through the GDR DMA node; both 2-rank and
# 8-rank containers mount it alongside the per-card nodes (2026-12-14 probes).
GDR_NODE = '/dev/cambricon_gdr'
REQUIRED_DEVICES = [CONTROL_NODE, GDR_NODE]

_CARD_COUNT = 8


def card_node(index):
    return '/dev/cambricon_dev%d' % index


def validate_uuid(value):
    if isinstance(value, bytes):
        value = value.decode('ascii')
    text = str(value or '').strip().upper()
    if (not text or text.lower() in ('n/a', '[n/a]', 'na', 'unknown', 'not supported')
            or any(character.isspace() for character in text)):
        raise ValueError('invalid Cambricon device UUID: %r' % (value,))
    return text


def validate_pci_bdf(value):
    import re
    text = str(value or '').strip()
    if not re.fullmatch(r'[0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7]', text):
        raise ValueError('invalid Cambricon PCI bus id: %r' % (value,))
    return text.lower()


def validate_device_set(devices):
    if not devices:
        raise ValueError('explicit nonempty device selection required')
    for device in devices:
        physical = device.get('host_physical_id')
        if type(physical) is not int or not 0 <= physical < _CARD_COUNT:
            raise ValueError('physical index must be a Cambricon card slot 0..%d' % (_CARD_COUNT - 1))
        if device.get('host_device_node') != card_node(physical) or device.get('container_node') != card_node(physical):
            raise ValueError('device node must be the driver-mapped ' + card_node(physical))
        if device.get('device_minor') != physical:
            raise ValueError('device minor must equal the card index')
    for field, normalize in (('host_physical_id', int), ('host_device_node', str),
                             ('uuid', validate_uuid), ('pci_bdf', validate_pci_bdf)):
        values = [normalize(d.get(field)) for d in devices]
        if len(set(values)) != len(devices):
            raise ValueError('duplicate device identity: ' + field)


def binding_records(devices, observed_uuids):
    """Join container-visible torch.mlu UUIDs to host records without guessing order.

    get_device_properties(N).uuid reports the UUID of the N-th mounted card in
    torch_mlu enumeration order; ``framework_logical_id`` follows that observed
    order. The probe asserts the observed order ascends with the card index
    (the day-1 allocation-attribution evidence), so an unexpected enumeration
    order fails the run instead of silently reordering ranks.
    """
    validate_device_set(devices)
    observed = [validate_uuid(value) for value in observed_uuids]
    logical_ids = {uuid: index for index, uuid in enumerate(observed)}
    if len(logical_ids) != len(observed) or set(observed) != {validate_uuid(d['uuid']) for d in devices}:
        raise ValueError('torch.mlu UUID set differs from the selected physical cards')
    ordered = sorted(devices, key=lambda device: device['host_physical_id'])
    if observed != [validate_uuid(device['uuid']) for device in ordered]:
        raise ValueError('torch.mlu enumeration order does not ascend with the card index')
    records = []
    for rank, device in enumerate(devices):
        uuid = validate_uuid(device['uuid'])
        logical = logical_ids[uuid]
        records.append(DeviceBinding(
            vendor='cambricon', host_physical_id=device['host_physical_id'],
            pci_bdf=validate_pci_bdf(device['pci_bdf']), serial_or_uuid=uuid,
            host_device_node=device['host_device_node'], container_device_node=device['container_node'],
            framework_local_rank=rank, framework_logical_id=logical, framework_device_name='mlu:' + str(logical),
            request_index=rank, resource_key='cambricon/' + uuid).record())
    return records


# Registered bounded performance scopes (2026-12-14 HWJ_0 evidence):
#   FP32   five verified small shapes pass at rel <= 1.1e-7 (budget 1e-4);
#          63.09 TFLOPS steady on the 8192-cube measurement shape.
#   BF16   same contract with the 8e-3 budget (rel <= 6.1e-3); 229.08 TFLOPS.
# FP16 registered after its probe passed the Base contract on the five small
# shapes and the 8192 sampled diagonal (2026-12-15). FP64 stays unregistered
# (fp64 matmul runs at fp32 precision on this stack — same as Biren); TF32's
# allow_tf32 flag IS wired on MLU (flip changes results — unlike Biren), but
# the bounded worker pins strict fp32, so a TF32 case would measure the fp32
# path; INT8 has no torch.mm entry (NotImplementedError) — same as Biren.
# Communication cases registered after the day-6 probes passed on HWJ_0
# (hybrid cpu:gloo,mlu:cncl).
PERFORMANCE_CASES = ('computation-FP32:MLU590', 'computation-BF16:MLU590', 'computation-FP16:MLU590',
                     'interconnect-MPI_intraserver:MLU590', 'interconnect-P2P_intraserver:MLU590')

# No resident telemetry agent is authorized by default; cnmon invocations are
# short-lived read-only queries.
KNOWN_READONLY_MONITORS = {}


def authorized_monitors():
    import os
    raw = os.environ.get('CAMBRICON_KNOWN_READONLY_MONITORS', '')
    return {name.strip() for name in raw.split(';') if name.strip()}


def validate_rank_count(case, ranks):
    """The P2P driver sends from rank 0 to rank 1. Only allreduce scales beyond two."""
    if type(ranks) is not int:
        raise ConfigurationError('Cambricon benchmark requires an integer local rank count')
    if case == 'interconnect-P2P_intraserver:MLU590':
        if ranks != 2:
            raise ConfigurationError('Cambricon P2P requires exactly two local ranks')
    elif case == 'interconnect-MPI_intraserver:MLU590':
        if not 2 <= ranks <= _CARD_COUNT:
            raise ConfigurationError('Cambricon allreduce requires 2..8 local ranks')
    elif ranks != 1:
        raise ConfigurationError('Cambricon computation requires one local rank')


class CambriconProvider:
    name = 'cambricon'
    display_name = 'Cambricon MLU590'
    benchmark_runtime_label = 'native-mlu'
    default_runtime_profile = 'torch210_mlu_candidate'
    supports_preflight = True
    supports_bounded_benchmark = True
    fallback_markers = ()

    @staticmethod
    def qualification_blocker(summary, host, monitor):
        # Apply the same eligibility rules to live runs and offline re-audits.
        if monitor.get('health_status') != 'observed-clean' or monitor.get('health_faults'):
            return 'missing or unhealthy measurement telemetry'
        if host.get('foreign_handles_authorized'):
            return 'shared device window authorized'
        lock = summary.get('static_plan', {}).get('runtime_lock', {}).get('image_manifest', {})
        if lock.get('validated') is not True or lock.get('release_stage') != 'validated':
            return 'candidate or unverified runtime'
        return None

    def runtime_root(self, base_dir, profile):
        if profile not in (None, self.default_runtime_profile):
            raise ConfigurationError('unqualified Cambricon runtime profile')
        return runtime_root(base_dir, self.name, profile or self.default_runtime_profile)

    def validate_config(self, config):
        if type(config.get('allow_readonly_smi_handles', False)) is not bool:
            raise ConfigurationError('allow_readonly_smi_handles must be boolean')
        if config.get('chip') != 'MLU590' or config.get('requires_privileged_root') is not False:
            raise ConfigurationError('Cambricon profile requires chip=MLU590 and nonprivileged containers')
        if config.get('host_mounts') != [] or config.get('required_devices') != REQUIRED_DEVICES:
            raise ConfigurationError('Cambricon profile has unreviewed mounts or required devices')
        if config.get('runtime_environment') != {}:
            raise ConfigurationError('Cambricon runtime_environment must be empty; the image is preconfigured')
        if config.get('shm_size') != '16g':
            raise ConfigurationError('Cambricon bounded probe requires shm_size=16g')

    def validate_selection(self, context):
        context.validate(require_selection=True)
        if context.physical_device_ids is None:
            raise ConfigurationError('Cambricon requires --physical-device-ids; legacy aliases are undefined')

    def validate_benchmark(self, request, assets):
        """Return the rank count fixed by the one-to-one MLU device mapping."""
        if request.case not in PERFORMANCE_CASES:
            raise ConfigurationError(
                'cambricon case is not registered for bounded performance — see docs/cambricon/validation.md')
        if request.case.startswith('computation-'):
            from base.benchmarks.computation_contract import validate_config
        else:
            from base.benchmarks.day6_contract import validate_config
        validate_config(assets.get('merged_config', {}), request.case)
        if request.allow_privileged_root:
            raise ConfigurationError('Cambricon performance uses nonprivileged containers')
        if not 30 <= request.context.timeout <= 600:
            raise ConfigurationError('Cambricon performance timeout must be 30..600 seconds')
        if request.result_dir is not None and request.context.result_root is not None:
            raise ConfigurationError('choose result-dir or result-root, not both')
        selected = request.context.selection_request()['requested_ids']
        if not set(selected).issubset(range(_CARD_COUNT)):
            raise ConfigurationError('Cambricon physical device selection is outside the inventory')
        ranks = len(selected)
        if request.nproc_per_node is not None and request.nproc_per_node != ranks:
            raise ConfigurationError('--nproc-per-node must match the selected Cambricon card count')
        validate_rank_count(request.case, ranks)
        return ranks

    def code_identity_files(self):
        """Repository files that define this vendor's bounded runtime identity."""
        return ('configs/cambricon_mlu_torch210.json', 'vendors/cambricon/runtime_bootstrap.sh')

    def benchmark_spec(self, base_dir, result_dir, config, host, image_id):
        return self.probe_spec(base_dir, result_dir, config, host, image_id)

    def inspect_host(self, config, requested, commands, directory, *, allow_shared=None):
        from base.vendors.cambricon import preflight
        return preflight.inspect_host(config, requested, commands, directory, allow_shared=allow_shared)

    def check_identity(self, first, second):
        from base.vendors.cambricon import preflight
        preflight.same_identity(first, second)

    def validate_image(self, manifest, observed):
        runtime.validate_manifest(manifest, observed)

    def lease_spec(self, host):
        return {'resource_keys': ['cambricon/' + d['uuid'] for d in host['devices']],
                'compatibility_paths': [Path('/tmp') / ('flagperf-cambricon-' + d['uuid'] + '.lock') for d in host['devices']]}

    def container_policy(self, config):
        # Single-node workers communicate inside the private network namespace.
        return {'network': 'none', 'ipc_namespace': 'private', 'pid_namespace': 'private',
                'privileged_root': False, 'read_only_root': True, 'cap_drop': ['ALL']}

    def probe_spec(self, base_dir, result_dir, config, host, image_id):
        from .recovery import labels
        control = result_dir / 'control'
        output = result_dir / 'artifacts'
        paths = [(str(base_dir), '/workspace/FlagPerf/base', False),
                 (str(control), '/run/flagperf', False),
                 (str(output), '/workspace/FlagPerf/results', True)]
        devices = [(d['host_device_node'], d['container_node'], 'rwm') for d in host['devices']]
        devices.append((CONTROL_NODE, CONTROL_NODE, 'rwm'))
        devices.append((GDR_NODE, GDR_NODE, 'rwm'))
        args = labels(host) + ['--network=none', '--ipc=private', '--cap-drop=ALL', '--security-opt=no-new-privileges',
                '--read-only', '--pids-limit=512', '--shm-size=' + config['shm_size'],
                # cap-drop ALL removes DAC_OVERRIDE, so container root needs the
                # host user's group to write the 0o770 artifacts mount.
                '--group-add', str(_host_gid()),
                '--tmpfs', '/tmp:rw,nosuid,size=512m',
                '--env', 'PYTHONDONTWRITEBYTECODE=1', '--env', 'PYTHONNOUSERSITE=1',
                '--env', 'XDG_CACHE_HOME=/tmp/cache']
        for source, target, perms in devices:
            args.extend(['--device', source + ':' + target + ':' + perms])
        for source, target, writable in paths:
            args.extend(['--mount', 'type=bind,src=%s,dst=%s%s' % (source, target, '' if writable else ',readonly')])
        args.extend(['--entrypoint', '/bin/bash', image_id,
                     '/workspace/FlagPerf/base/vendors/cambricon/runtime_bootstrap.sh',
                     '--context', '/run/flagperf/host-context.json', '--output', '/workspace/FlagPerf/results'])
        return args, {'image_id': image_id, 'devices': devices, 'mounts': paths,
                      'network': 'none'}

    def resolve_bindings(self, host, context_hash, result):
        if result.get('schema_version') != 1 or result.get('context_sha256') != context_hash:
            raise RuntimeError('runtime binding context/hash mismatch')
        expected = binding_records(host['devices'], result['observed_uuids'])
        if result.get('bindings') != expected:
            raise RuntimeError('runtime bindings differ from the host UUID join')
        return [DeviceBinding(**record) for record in expected]

    def bindings(self, preflight, selected):
        raise ConfigurationError('Cambricon bindings require container UUID evidence; use the bounded path')

    def preflight(self, *args, **kwargs):
        raise ConfigurationError('use benchmark preflight for Cambricon identity qualification')

    def monitor_targets(self, host, selected=None):
        return [{'physical_id': d['host_physical_id'], 'pci_bdf': d['pci_bdf'], 'uuid': d['uuid'],
                 'device_id': 'cambricon/' + d['uuid']} for d in host['devices']]

    def monitor_policy(self, enabled):
        return {'enabled': enabled, 'vendor': self.name,
                'collector': 'cnmon info text per round',
                'target_interval_s': 1.0, 'required_samples_per_target': 10,
                'target_resource': 'cambricon-device', 'automatic_workload_extension': False,
                'metric_fields': [{'key': 'utilization_percent', 'label': 'Device utilization', 'unit': '%'},
                                  {'key': 'used_memory_mib', 'label': 'Allocated device memory', 'unit': 'MiB'}]}

    def create_monitor(self, targets):
        from base.monitoring.cambricon_usage import UsageMonitor
        return UsageMonitor(targets)

    def rank_target(self, targets, selected, local_rank, binding):
        matches = [t for t in targets if binding and t['device_id'] == binding.resource_key]
        return matches[0] if len(matches) == 1 else None

    def measurement_identity(self, target, binding):
        return {'vendor': self.name, 'device_id': target['device_id'], 'binding': binding.record()}


def _host_gid():
    import os
    return getattr(os, 'getgid', lambda: 0)()
