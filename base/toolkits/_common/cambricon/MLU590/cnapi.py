# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Minimal ctypes bindings for the locked image's NeuWare cnrt runtime.

The Toolkit uses synchronous memory copies, explicit device synchronization
and separate host and device allocations. Every raw CNRT status is checked
once at the ctypes boundary. The higher-level methods raise on failure.

memcpy kind constants (probed 2026-12-14 on HWJ_0, libcnrt 7.7.3):
    CNRT_MEM_TRANS_DIR_HOST2DEV = 0
    CNRT_MEM_TRANS_DIR_DEV2DEV  = 1
    CNRT_MEM_TRANS_DIR_DEV2HOST = 2
(order differs from the SUPA numbering, which the caller never sees: this
module exposes the cambricon constants directly).

Peer copies go through cnrtMemcpyPeer, which performed correctly without any
explicit enable step on this stack (peer-access enable symbols are absent
from libcnrt 7.7.x; the 16-byte probe copy in peer_access_check() is the
authoritative gate).
"""
import ctypes as C
import os
from contextlib import ExitStack
from pathlib import Path

CNRT_DEFAULT = '/usr/local/neuware/lib64/libcnrt.so'

CNRT_H2D, CNRT_D2D, CNRT_D2H = 0, 1, 2
CNRT_SUCCESS = 0


class CnrtError(RuntimeError):
    pass


class CnrtRuntime:
    def __init__(self):
        path = os.environ.get('CAMBRICON_CNRT', CNRT_DEFAULT)
        if not Path(path).is_file():
            raise CnrtError('cnrt runtime library missing: ' + path)
        self.rt = C.CDLL(path)
        self._bind()

    def _bind(self):
        rt = self.rt
        signatures = {
            'cnrtGetDeviceCount': [C.POINTER(C.c_int)],
            'cnrtSetDevice': [C.c_int],
            'cnrtGetDevice': [C.POINTER(C.c_int)],
            'cnrtMalloc': [C.POINTER(C.c_void_p), C.c_size_t],
            'cnrtFree': [C.c_void_p],
            'cnrtHostMalloc': [C.POINTER(C.c_void_p), C.c_size_t, C.c_int],
            'cnrtFreeHost': [C.c_void_p],
            'cnrtMemcpy': [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int],
            'cnrtMemcpyPeer': [C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_size_t],
            'cnrtSyncDevice': [],
            'cnrtMemset': [C.c_void_p, C.c_int, C.c_size_t],
        }
        for name, args in signatures.items():
            fn = getattr(rt, name)
            fn.argtypes = args
            fn.restype = C.c_int

    @staticmethod
    def check(rc, what):
        if type(rc) is not int or rc != CNRT_SUCCESS:
            raise CnrtError('%s failed rc=%r' % (what, rc))

    def set_device(self, ordinal):
        self.check(self.rt.cnrtSetDevice(ordinal), 'cnrtSetDevice')

    def current_device(self):
        index = C.c_int()
        self.check(self.rt.cnrtGetDevice(C.byref(index)), 'cnrtGetDevice')
        return index.value

    def device_count(self):
        count = C.c_int()
        self.check(self.rt.cnrtGetDeviceCount(C.byref(count)), 'cnrtGetDeviceCount')
        return count.value

    def malloc_device(self, size):
        ptr = C.c_void_p()
        self.check(self.rt.cnrtMalloc(C.byref(ptr), C.c_size_t(self._size(size))), 'cnrtMalloc')
        if not ptr.value:
            raise CnrtError('cnrtMalloc returned a null buffer')
        return ptr

    def free(self, ptr):
        self.check(self.rt.cnrtFree(ptr), 'cnrtFree')

    def malloc_host(self, size):
        ptr = C.c_void_p()
        rc = self.rt.cnrtHostMalloc(C.byref(ptr), C.c_size_t(self._size(size)), C.c_int(0))
        self.check(rc, 'cnrtHostMalloc')
        if not ptr.value:
            raise CnrtError('cnrtHostMalloc returned a null buffer')
        return ptr

    def free_host(self, ptr):
        self.check(self.rt.cnrtFreeHost(ptr), 'cnrtFreeHost')

    def device_synchronize(self):
        self.check(self.rt.cnrtSyncDevice(), 'cnrtSyncDevice')

    @staticmethod
    def _size(value):
        return getattr(value, 'value', value)

    def memset(self, ptr, byte, size):
        self.check(self.rt.cnrtMemset(ptr, byte, self._size(size)), 'cnrtMemset')

    def memcpy(self, dst, src, size, kind):
        self.check(self.rt.cnrtMemcpy(dst, src, C.c_size_t(self._size(size)), C.c_int(kind)), 'cnrtMemcpy')

    def memcpy_peer(self, dst, dst_ordinal, src, src_ordinal, size):
        self.check(self.rt.cnrtMemcpyPeer(dst, C.c_int(dst_ordinal), src, C.c_int(src_ordinal),
                                          C.c_size_t(self._size(size))), 'cnrtMemcpyPeer')

    def _free_on_device(self, ordinal, ptr):
        self.set_device(ordinal)
        self.free(ptr)

    def peer_access_check(self, source_ordinal, destination_ordinal):
        """Check the actual endpoint pair, restoring the caller's device even on error."""
        probe = 16
        pattern = b'P' * probe
        with ExitStack() as cleanup:
            cleanup.callback(self.set_device, self.current_device())
            self.set_device(source_ordinal)
            src = self.malloc_device(probe)
            cleanup.callback(self._free_on_device, source_ordinal, src)
            self.memcpy(src, pattern, probe, CNRT_H2D)
            self.set_device(destination_ordinal)
            dst = self.malloc_device(probe)
            cleanup.callback(self._free_on_device, destination_ordinal, dst)
            self.memset(dst, 0, probe)
            self.device_synchronize()
            self.set_device(source_ordinal)
            self.memcpy_peer(dst, destination_ordinal, src, source_ordinal, probe)
            self.device_synchronize()
            self.set_device(destination_ordinal)
            readback = C.create_string_buffer(probe)
            self.memcpy(readback, dst, probe, CNRT_D2H)
            if readback.raw != pattern:
                raise CnrtError('peer access unavailable from %d to %d '
                                '(probe copy mismatch)' % (source_ordinal, destination_ordinal))


class MluIdentity:
    """torch.mlu UUID readback over the mounted card set, in driver order.

    device_properties(N).uuid equals the cnmon UUID of host card N (day-1
    allocation attribution, HWJ_0 2026-12-14), so this join needs no vendor
    management library inside the container.
    """

    def __init__(self):
        import torch
        import torch_mlu  # noqa: F401
        self.torch = torch

    def uuids(self):
        count = self.torch.mlu.device_count()
        # Uppercase canonical form matches the host cnmon-derived slot table
        # (provider.validate_uuid uppercases); torch reports the uuid lowercase.
        return [str(self.torch.mlu.get_device_properties(index).uuid).strip().upper()
                for index in range(count)]

    def memory_info_mib(self, index):
        was = self.torch.mlu.current_device()
        self.torch.mlu.set_device(index)
        try:
            free_bytes, total_bytes = self.torch.mlu.mem_get_info()
        finally:
            self.torch.mlu.set_device(was)
        total = int(total_bytes) // (2 ** 20)
        free = int(free_bytes) // (2 ** 20)
        return {'total_memory_mib': total, 'free_memory_mib': free,
                'used_memory_mib': total - free}
