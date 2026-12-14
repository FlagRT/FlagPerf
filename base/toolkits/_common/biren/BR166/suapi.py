"""Minimal ctypes bindings for the locked image's supa runtime and SuBlas.

Only the API surface the Toolkit measures through: device enumeration/PCI
identity, memory allocation (device + pinned host), synchronous/async copies
(pageable and pinned, intra-device and peer), streams, and the SuBlas legacy
entries sublasGemmEx / sublasScopy. Everything else stays out: no kernel
launch, no sublasLt, no compiler toolchain.

Enum values mirror the locked SDK headers
(supa/include/device/supa_common_types.h, supa/include/device/library_types.h,
sublas/include/sublas.h); an import-time spot check against
suGetErrorName/suGetStatusName keeps the loaded library honest.
"""
import ctypes as C
import os
from pathlib import Path

RT_DEFAULT = '/usr/local/birensupa/sdk/latest/supa/lib/libsupa-runtime.so'
BLAS_DEFAULT = '/usr/local/birensupa/sdk/latest/sublas/lib/libsublas.so'

SU_SUCCESS = 0
# suMemcpyKind (supa_common_types.h)
SU_H2H, SU_H2D, SU_D2H, SU_D2D, SU_DEFAULT = 0, 1, 2, 3, 4
# suDataType (library_types.h)
SU_R_32F = 0
SU_R_16BF = 14
# sublas enums (sublas.h)
SUBLAS_OP_N = 0
SUBLAS_COMPUTE_32F = 68
SUBLAS_GEMM_DFALT = -1


class SuError(RuntimeError):
    pass


def _normalize_pci(raw):
    """suDeviceGetPCIBusId prints the short domain (0000:63:00.0); the host
    inventory keys on the 8-hex canonical form (00000000:63:00.0)."""
    domain, rest = raw.split(':', 1)
    return '%08x:%s' % (int(domain, 16), rest.lower())


class SupaRuntime:
    def __init__(self):
        path = os.environ.get('BIREN_SUPA_RUNTIME', RT_DEFAULT)
        if not Path(path).is_file():
            raise SuError('supa runtime library missing: ' + path)
        self.rt = C.CDLL(path)
        self._bind()

    def _bind(self):
        rt = self.rt
        rt.suGetDeviceCount.argtypes = [C.POINTER(C.c_int)]
        rt.suSetDevice.argtypes = [C.c_int]
        rt.suGetDevice.argtypes = [C.POINTER(C.c_int)]
        rt.suDeviceGetPCIBusId.argtypes = [C.c_char_p, C.c_int, C.c_int]
        rt.suMallocDevice.argtypes = [C.POINTER(C.c_void_p), C.c_size_t]
        rt.suFree.argtypes = [C.c_void_p]
        rt.suMallocHost.argtypes = [C.POINTER(C.c_void_p), C.c_size_t, C.c_uint]
        rt.suFreeHost.argtypes = [C.c_void_p]
        rt.suMemset.argtypes = [C.c_void_p, C.c_int, C.c_size_t]
        rt.suMemcpy.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int]
        rt.suMemcpyAsync.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p, C.c_int]
        rt.suMemcpyPeer.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_size_t]
        rt.suMemcpyPeerAsync.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_size_t, C.c_void_p]
        rt.suStreamCreate.argtypes = [C.POINTER(C.c_void_p)]
        rt.suStreamDestroy.argtypes = [C.c_void_p]
        rt.suStreamSynchronize.argtypes = [C.c_void_p]
        rt.suDeviceSynchronize.restype = C.c_int
        rt.suDeviceCanAccessPeer.argtypes = [C.POINTER(C.c_int), C.c_int, C.c_int]
        rt.suDeviceEnablePeerAccess.argtypes = [C.c_int, C.c_uint]
        rt.suGetErrorName.restype = C.c_char_p

    def check(self, rc, what):
        if rc != SU_SUCCESS:
            name = self.rt.suGetErrorName(rc)
            raise SuError('%s failed rc=%d %s' % (what, rc, (name or b'?').decode(errors='replace')))

    def device_count(self):
        count = C.c_int()
        self.check(self.rt.suGetDeviceCount(C.byref(count)), 'suGetDeviceCount')
        return count.value

    def pci_bus_id(self, ordinal):
        buf = C.create_string_buffer(64)
        self.check(self.rt.suDeviceGetPCIBusId(buf, 64, ordinal), 'suDeviceGetPCIBusId')
        return _normalize_pci(buf.value.decode())

    def malloc_device(self, size):
        ptr = C.c_void_p()
        self.check(self.rt.suMallocDevice(C.byref(ptr), C.c_size_t(size)), 'suMallocDevice')
        return ptr

    def malloc_host(self, size):
        ptr = C.c_void_p()
        rc = self.rt.suMallocHost(C.byref(ptr), C.c_size_t(size), C.c_uint(0))
        self.check(rc, 'suMallocHost')
        return ptr

    def stream(self):
        handle = C.c_void_p()
        self.check(self.rt.suStreamCreate(C.byref(handle)), 'suStreamCreate')
        return handle


class Sublas:
    def __init__(self):
        path = os.environ.get('BIREN_SUBLAS', BLAS_DEFAULT)
        if not Path(path).is_file():
            raise SuError('libsublas missing: ' + path)
        self.blas = C.CDLL(path)
        blas = self.blas
        blas.sublasCreate.argtypes = [C.POINTER(C.c_void_p)]
        blas.sublasDestroy.argtypes = [C.c_void_p]
        blas.sublasSetStream.argtypes = [C.c_void_p, C.c_void_p]
        blas.sublasGemmEx.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
                                      C.c_void_p, C.c_void_p, C.c_int, C.c_int,
                                      C.c_void_p, C.c_int, C.c_int,
                                      C.c_void_p, C.c_void_p, C.c_int, C.c_int,
                                      C.c_int, C.c_int]
        blas.sublasScopy.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_void_p, C.c_int]
        blas.sublasGetStatusName.restype = C.c_char_p
        blas.sublasGetStatusName.argtypes = [C.c_int]
        # loaded-library spot check: the status names must match the header
        # constants this module hardcodes.
        if blas.sublasGetStatusName(13) != b'SUBLAS_STATUS_EXECUTION_FAILED':
            raise SuError('loaded libsublas status table differs from the locked header constants')

    def check(self, rc, what):
        if rc != SU_SUCCESS:
            name = self.blas.sublasGetStatusName(rc)
            raise SuError('%s failed rc=%d %s' % (what, rc, (name or b'?').decode(errors='replace')))

    def create(self):
        handle = C.c_void_p()
        self.check(self.blas.sublasCreate(C.byref(handle)), 'sublasCreate')
        return handle

    def set_stream(self, handle, stream):
        self.check(self.blas.sublasSetStream(handle, stream), 'sublasSetStream')

    def gemm_f32(self, handle, m, n, k, alpha, a_ptr, lda, b_ptr, ldb, beta, c_ptr, ldc):
        al = C.c_float(alpha)
        be = C.c_float(beta)
        rc = self.blas.sublasGemmEx(handle, SUBLAS_OP_N, SUBLAS_OP_N, m, n, k,
                                    C.byref(al), a_ptr, SU_R_32F, lda,
                                    b_ptr, SU_R_32F, ldb,
                                    C.byref(be), c_ptr, SU_R_32F, ldc,
                                    SUBLAS_COMPUTE_32F, SUBLAS_GEMM_DFALT)
        self.check(rc, 'sublasGemmEx FP32')

    def scopy_f32(self, handle, count, x_ptr, y_ptr):
        self.check(self.blas.sublasScopy(handle, count, x_ptr, 1, y_ptr, 1), 'sublasScopy')


class BrmlIdentity:
    """pybrml UUID readback over the mounted card set, in driver order.

    Driver enumeration order ascends with the card index (stack.lock.yaml
    mapping evidence, re-asserted per child), so brml index i belongs to the
    i-th smallest mounted card; the runner passes the full mounted slot list
    so this order is checked instead of assumed.
    """

    def __init__(self):
        import pybrml
        self.pybrml = pybrml
        pybrml.brmlInit()

    def uuids(self):
        from base.vendors.biren.provider import validate_uuid
        count = self.pybrml.brmlDeviceGetCount()
        count = getattr(count, 'value', count)
        uuids = []
        for index in range(count):
            handle = self.pybrml.brmlDeviceGetHandleByIndex(index)
            uuids.append(validate_uuid(self.pybrml.brmlDeviceGetUUID(handle)))
        return uuids

    def memory_info_mib(self, index):
        handle = self.pybrml.brmlDeviceGetHandleByIndex(index)
        info = self.pybrml.brmlDeviceGetMemoryInfo_v2(handle)
        # brml reports bytes (Base container_probe divides by 2**20 as well).
        total = int(info.total) // (2 ** 20)
        used = int(info.used) // (2 ** 20)
        return {'total_memory_mib': total, 'used_memory_mib': used,
                'free_memory_mib': total - used}
