"""Native implementation and collective backend are independent chip contracts."""
from types import MappingProxyType

from base.vendors.protocol import ConfigurationError


NATIVE_IMPLEMENTATIONS = MappingProxyType({
    'P800': 'native-xpytorch',
    'PPU': 'native-xpytorch',
    'BR166': 'native-supa',
})

_COMMUNICATION_BACKENDS = {
    'P800': 'cpu:gloo,cuda:flagcx',
    'PPU': 'cpu:gloo,cuda:nccl',
    'BR166': 'cpu:gloo,supa:sccl',
}


def communication_backend(chip):
    try:
        return _COMMUNICATION_BACKENDS[chip]
    except KeyError:
        raise ConfigurationError('unknown communication chip: ' + str(chip)) from None


def validate_native_stack(config, chip, *, collective=False):
    if chip not in NATIVE_IMPLEMENTATIONS:
        raise ConfigurationError('unknown native chip: ' + str(chip))
    implementation = NATIVE_IMPLEMENTATIONS[chip]
    backend = communication_backend(chip) if collective else 'gloo'
    if config.get('IMPLEMENTATION') != implementation or config.get('DIST_BACKEND') != backend:
        raise ConfigurationError(f'{chip} requires {implementation} and {backend}')
