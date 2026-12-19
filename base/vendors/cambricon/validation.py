# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Run standalone validation probes with the Base lease and container lifecycle."""
import argparse
import json
from pathlib import Path
import re
import signal
import sys
import tempfile
import time
import uuid

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from base.executors.common import DeviceLease, load_host_config, validate_runtime_identity
from base.executors.lifecycle import HostCommands, ManagedContainer, save
from base.vendors.cambricon.provider import CambriconProvider, REQUIRED_DEVICES, card_node
from base.vendors.cambricon.recovery import PROJECT, labels


def parse_cards(value):
    if not re.fullmatch(r'[0-7](,[0-7])*', value):
        raise ValueError('expected physical slots 0..7 separated by commas')
    ids = list(map(int, value.split(',')))
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate physical slot')
    return ids


def container_spec(host, image, args):
    mounts = [(str(PROJECT / 'base'), '/workspace/FlagPerf/base', False), (str(PROJECT), '/w', False)]
    for path, destination, writable in ((args.training_output, '/tmp/trainout', True),
                                        (args.record_output, '/out', True),
                                        (args.models, '/models', False), (args.targets, '/targets', False)):
        if path is not None:
            if writable:
                path.mkdir(parents=True, exist_ok=True)
            if not path.is_dir():
                raise ValueError('missing mount directory: ' + str(path))
            mounts.append((str(path.resolve()), destination, writable))
    nodes = [card_node(d['host_physical_id']) for d in host['devices']] + REQUIRED_DEVICES
    devices = [(node, node, 'rwm') for node in nodes]
    options = labels(host) + ['--network=none', '--ipc=private', '--read-only', '--cap-drop=ALL',
                              '--security-opt=no-new-privileges', '--tmpfs', '/tmp:rw,nosuid,size=2g',
                              '--shm-size=1g', '--env', 'HOME=/tmp', '--env', 'PYTHONDONTWRITEBYTECODE=1']
    for device in devices:
        options.extend(['--device', ':'.join(device)])
    for source, dest, writable in mounts:
        options.extend(['--mount', 'type=bind,src=%s,dst=%s%s' % (source, dest, '' if writable else ',readonly')])
    options.extend(['--entrypoint', '/bin/bash', image, '-lc', 'set -eo pipefail\n' + args.command])
    return options, dict(image_id=image, devices=devices, mounts=mounts, network='none')


def execute(args, directory, commands):
    provider = CambriconProvider()
    _, config = load_host_config(PROJECT / 'base/configs/cambricon_mlu_torch210.json')
    images = json.loads(commands.checked(['docker', 'image', 'inspect', config['image']])['stdout'])
    if len(images) != 1:
        raise RuntimeError('ambiguous validation image')
    lock = validate_runtime_identity(config, images[0], allow_candidate=args.allow_candidate_runtime)
    provider.validate_image(json.loads(Path(lock['image_manifest']['path']).read_text()), images[0])

    def inspect(stage):
        return provider.inspect_host(config, args.cards, commands, directory / stage, allow_shared=args.shared)

    host = inspect('preflight')
    run_id = 'validation-' + uuid.uuid4().hex
    with DeviceLease([], run_id=run_id, kind='validation', **provider.lease_spec(host)) as lease:
        save(directory / 'lease.json', lease.record())
        locked = inspect('locked-preflight')
        provider.check_identity(host, locked)
        container = ManagedContainer(commands, directory, 'flagperf-' + run_id, run_id)
        try:
            container.create(*container_spec(locked, images[0]['Id'], args))
            container.start()
            result = container.wait(time.monotonic() + 1800)
        finally:
            cleanup = container.cleanup()
            if cleanup['container_absent'] is not True:
                raise RuntimeError('validation container cleanup unconfirmed')
            provider.check_identity(locked, inspect('postflight'))
        logs = json.loads((directory / 'container-logs.json').read_text())
        print(logs['stdout'], end='')
        print(logs['stderr'], end='', file=sys.stderr)
        if logs['returncode']:
            raise RuntimeError('failed to collect validation logs')
        # Raw probes have no "partial" protocol. A nonzero command is a failure.
        return int(result != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cards', type=parse_cards, required=True)
    parser.add_argument('--shared', action='store_true')
    parser.add_argument('--allow-candidate-runtime', action='store_true')
    for option in ('--training-output', '--record-output', '--models', '--targets'):
        parser.add_argument(option, type=Path)
    parser.add_argument('command')
    args = parser.parse_args()
    directory = Path(tempfile.mkdtemp(prefix='flagperf-mlu-validation-'))
    print('Validation evidence:', directory, file=sys.stderr)

    def interrupt(signum, frame):
        raise KeyboardInterrupt('validation interrupted')

    signal.signal(signal.SIGTERM, interrupt)
    try:
        return execute(args, directory, HostCommands())
    except (Exception, KeyboardInterrupt) as exc:
        print('Validation failed:', exc, file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
