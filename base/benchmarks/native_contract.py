"""Native implementation and collective backend are independent chip contracts."""
from types import MappingProxyType

from base.vendors.protocol import ConfigurationError


NATIVE_IMPLEMENTATIONS = MappingProxyType({
    'P800': 'native-xpytorch',
    'PPU': 'native-xpytorch',
    'BR166': 'native-supa',
    'MLU590': 'native-mlu',
})

_COMMUNICATION_BACKENDS = {
    'P800': 'cpu:gloo,cuda:flagcx',
    'PPU': 'cpu:gloo,cuda:nccl',
    'BR166': 'cpu:gloo,supa:sccl',
    # torch_mlu registers the 'cncl' ProcessGroup backend (CNCL 1.30.x,
    # devices mlu+cpu). The hybrid backend is required: pure 'cncl' fails
    # the CPU-tensor broadcast every DDP shape verification performs
    # ("No backend type associated with device type cpu", 2026-12-14),
    # while cpu:gloo,mlu:cncl passes 2-rank allreduce/broadcast/P2P.
    'MLU590': 'cpu:gloo,mlu:cncl',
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
