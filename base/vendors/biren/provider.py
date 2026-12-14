# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Biren BR166 host policy and the explicit two-phase runtime binding contract.

Registered compute and communication cases share the bounded host lifecycle.
The capability matrix and per-precision evidence live in docs/biren/validation.md.
"""
from pathlib import Path

from base.vendors.protocol import ConfigurationError, DeviceBinding, runtime_root
from base.vendors.biren import runtime
# preflight is imported lazily inside inspect_host/check_identity: it imports
# this module's identity helpers, so a top-level import would be circular.

CONTROL_NODE = '/dev/biren-m'


def card_node(index):
    return '/dev/biren/card_%d' % index


def validate_uuid(value):
    if isinstance(value, bytes):
        value = value.decode('ascii')
    text = str(value or '').strip().upper()
    if (not text or text.lower() in ('n/a', '[n/a]', 'na', 'unknown', 'not supported')
            or any(character.isspace() for character in text)):
        raise ValueError('invalid Biren device UUID: %r' % (value,))
    return text


def validate_pci_bdf(value):
    import re
    text = str(value or '').strip()
    if not re.fullmatch(r'[0-9A-Fa-f]{8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7]', text):
        raise ValueError('invalid Biren PCI bus id: %r' % (value,))
    return text.lower()


def validate_device_set(devices):
    if not devices:
        raise ValueError('explicit nonempty device selection required')
    for device in devices:
        physical = device.get('host_physical_id')
        if type(physical) is not int or not 0 <= physical <= 7:
            raise ValueError('physical index must be a Biren card slot 0..7')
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
    """Join container-visible pybrml UUIDs to host records without guessing order.

    torch.supa has no framework device UUID property, so the worker reports the
    pybrml UUID readback of the mounted card set, in brml enumeration order;
    ``framework_logical_id`` follows that observed order exactly like the PPU
    UUID join. The probe additionally asserts the observed order ascends with
    the card index (the stack.lock.yaml mapping evidence), so an unexpected
    enumeration order fails the run instead of silently reordering ranks.
    """
    validate_device_set(devices)
    observed = [validate_uuid(value) for value in observed_uuids]
    logical_ids = {uuid: index for index, uuid in enumerate(observed)}
    if len(logical_ids) != len(observed) or set(observed) != {validate_uuid(d['uuid']) for d in devices}:
        raise ValueError('pybrml UUID set differs from the selected physical cards')
    records = []
    for rank, device in enumerate(devices):
        uuid = validate_uuid(device['uuid'])
        logical = logical_ids[uuid]
        records.append(DeviceBinding(
            vendor='biren', host_physical_id=device['host_physical_id'],
            pci_bdf=validate_pci_bdf(device['pci_bdf']), serial_or_uuid=uuid,
            host_device_node=device['host_device_node'], container_device_node=device['container_node'],
            framework_local_rank=rank, framework_logical_id=logical, framework_device_name=f'supa:{logical}',
            request_index=rank, resource_key='biren/' + uuid).record())
    return records


# Registered bounded performance scopes (2026-12-01 BR_0 evidence):
#   FP32   five verified small shapes + 8192 row/column cross-product pass;
#          43.8 TFLOPS steady, device execution confirmed (93 % utilization).
#   BF16   same contract with the 8e-3 budget; 70.3 TFLOPS steady.
# FP16 crashes in SUDNN (SIGSEGV), FP64 returns fp32 precision, TF32's
# allow_tf32 flag has no effect, and INT8 falls back to CPU — those selectors
# stay unregistered and are recorded in docs/biren/validation.md.
PERFORMANCE_CASES = ('computation-FP32:BR166', 'computation-BF16:BR166',
                     'interconnect-MPI_intraserver:BR166', 'interconnect-P2P_intraserver:BR166')

# No resident telemetry agent is authorized by default; brsmi invocations are
# short-lived read-only queries.
KNOWN_READONLY_MONITORS = {}


def authorized_monitors():
    import os
    raw = os.environ.get('BIREN_KNOWN_READONLY_MONITORS', '')
    return {name.strip() for name in raw.split(';') if name.strip()}


class BirenProvider:
    name = 'biren'
    display_name = 'Biren BR166'
    default_runtime_profile = 'torch280_brn_candidate'
    supports_preflight = True
    supports_bounded_benchmark = True
    fallback_markers = ()

    def runtime_root(self, base_dir, profile):
        if profile not in (None, self.default_runtime_profile):
            raise ConfigurationError('unqualified Biren runtime profile')
        return runtime_root(base_dir, self.name, profile or self.default_runtime_profile)

    def validate_config(self, config):
        if type(config.get('allow_readonly_smi_handles', False)) is not bool:
            raise ConfigurationError('allow_readonly_smi_handles must be boolean')
        if config.get('chip') != 'BR166' or config.get('requires_privileged_root') is not False:
            raise ConfigurationError('Biren profile requires chip=BR166 and nonprivileged containers')
        if config.get('host_mounts') != [] or config.get('required_devices') != [CONTROL_NODE]:
            raise ConfigurationError('Biren profile has unreviewed mounts or required devices')
        if config.get('runtime_environment') != {}:
            raise ConfigurationError('Biren runtime_environment must be empty; the image is preconfigured')
        if config.get('shm_size') != '16g':
            raise ConfigurationError('Biren bounded probe requires shm_size=16g')

    def validate_selection(self, context):
        context.validate(require_selection=True)
        if context.physical_device_ids is None:
            raise ConfigurationError('Biren requires --physical-device-ids; legacy aliases are undefined')

    def validate_benchmark(self, request, assets):
        if request.case not in PERFORMANCE_CASES:
            raise ConfigurationError(
                'biren case is not registered for bounded performance; see docs/biren/validation.md')
        if request.case.startswith('computation-'):
            from base.benchmarks.computation_contract import validate_config
        else:
            from base.benchmarks.day6_contract import validate_config
        validate_config(assets.get('merged_config', {}), request.case)
        if request.allow_privileged_root:
            raise ConfigurationError('Biren performance uses nonprivileged containers')
        if not 30 <= request.context.timeout <= 600:
            raise ConfigurationError('Biren performance timeout must be 30..600 seconds')
        if request.result_dir is not None and request.context.result_root is not None:
            raise ConfigurationError('choose result-dir or result-root, not both')

    def code_identity_files(self):
        """Repository files that define this vendor's bounded runtime identity."""
        return ('configs/biren_brn_torch280.yaml', 'vendors/biren/runtime_bootstrap.sh')

    def benchmark_spec(self, base_dir, result_dir, config, host, image_id):
        return self.probe_spec(base_dir, result_dir, config, host, image_id)

    def inspect_host(self, config, requested, commands, directory, *, allow_shared=None):
        from base.vendors.biren import preflight
        return preflight.inspect_host(config, requested, commands, directory, allow_shared=allow_shared)

    def check_identity(self, first, second):
        from base.vendors.biren import preflight
        preflight.same_identity(first, second)

    def validate_image(self, manifest, observed):
        runtime.validate_manifest(manifest, observed)

    def lease_spec(self, host):
        return {'resource_keys': ['biren/' + d['uuid'] for d in host['devices']],
                'compatibility_paths': [Path('/tmp') / ('flagperf-biren-' + d['uuid'] + '.lock') for d in host['devices']]}

    def container_policy(self, config):
        # torch.supa needs no network and the bounded case is single-rank, so
        # the container runs with --network=none (no egress, no bridge).
        return {'network': 'none', 'ipc_namespace': 'private', 'pid_namespace': 'private',
                'privileged_root': False, 'read_only_root': True, 'cap_drop': ['ALL']}

    def probe_spec(self, base_dir, result_dir, config, host, image_id):
        control = result_dir / 'control'
        output = result_dir / 'artifacts'
        paths = [(str(base_dir), '/workspace/FlagPerf/base', False),
                 (str(control), '/run/flagperf', False),
                 (str(output), '/workspace/FlagPerf/results', True)]
        devices = [(d['host_device_node'], d['container_node'], 'rwm') for d in host['devices']]
        devices.append((CONTROL_NODE, CONTROL_NODE, 'rwm'))
        args = ['--network=none', '--ipc=private', '--cap-drop=ALL', '--security-opt=no-new-privileges',
                '--read-only', '--pids-limit=512', '--shm-size=' + config['shm_size'],
                # cap-drop ALL removes DAC_OVERRIDE, so container root needs the
                # host user's group to write the 0o770 artifacts mount.
                '--group-add', str(_host_gid()),
                '--tmpfs', '/tmp:rw,nosuid,size=512m',
                '--env', 'BIREN_LOG_DIR=/tmp/birenlog',
                '--env', 'PYTHONDONTWRITEBYTECODE=1', '--env', 'PYTHONNOUSERSITE=1',
                '--env', 'XDG_CACHE_HOME=/tmp/cache']
        for source, target, perms in devices:
            args.extend(['--device', source + ':' + target + ':' + perms])
        for source, target, writable in paths:
            args.extend(['--mount', 'type=bind,src=%s,dst=%s%s' % (source, target, '' if writable else ',readonly')])
        args.extend(['--entrypoint', '/bin/bash', image_id,
                     '/workspace/FlagPerf/base/vendors/biren/runtime_bootstrap.sh',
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
        raise ConfigurationError('Biren bindings require container UUID evidence; use the bounded path')

    def preflight(self, *args, **kwargs):
        raise ConfigurationError('use benchmark preflight for Biren identity qualification')

    def monitor_targets(self, host, selected=None):
        return [{'physical_id': d['host_physical_id'], 'pci_bdf': d['pci_bdf'], 'uuid': d['uuid'],
                 'device_id': 'biren/' + d['uuid']} for d in host['devices']]

    def monitor_policy(self, enabled):
        return {'enabled': enabled, 'vendor': self.name,
                'collector': 'brsmi gpu --query-gpu csv per round',
                'target_interval_s': 1.0, 'required_samples_per_target': 10,
                'target_resource': 'biren-device', 'automatic_workload_extension': False,
                'metric_fields': [{'key': 'utilization_percent', 'label': 'Device utilization', 'unit': '%'},
                                  {'key': 'used_memory_mib', 'label': 'Allocated device memory', 'unit': 'MiB'}]}

    def create_monitor(self, targets):
        from monitoring.biren_usage import UsageMonitor
        return UsageMonitor(targets)

    def rank_target(self, targets, selected, local_rank, binding):
        matches = [t for t in targets if binding and t['device_id'] == binding.resource_key]
        return matches[0] if len(matches) == 1 else None

    def measurement_identity(self, target, binding):
        return {'vendor': self.name, 'device_id': target['device_id'], 'binding': binding.record()}


def _host_gid():
    import os
    return getattr(os, 'getgid', lambda: 0)()
