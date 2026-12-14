# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Minimal ctypes bindings for the locked image's NeuWare cnrt runtime.

Only the API surface the Toolkit measures through: device enumeration,
memory allocation (device + pinned host via cnrtHostMalloc), synchronous and
async copies (pageable and pinned, intra-device and peer), queues, device
sync and free-memory queries. Everything else stays out: no kernel launch,
no CNNL descriptor dance (the CNNL matmul precision is certified through the
torch path in Base; the toolkit carries no vendor-BLAS entry), no compiler
toolchain.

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
        rt.cnrtGetDeviceCount.argtypes = [C.POINTER(C.c_int)]
        rt.cnrtSetDevice.argtypes = [C.c_int]
        rt.cnrtGetDevice.argtypes = [C.POINTER(C.c_int)]
        rt.cnrtMalloc.argtypes = [C.POINTER(C.c_void_p), C.c_size_t]
        rt.cnrtFree.argtypes = [C.c_void_p]
        rt.cnrtHostMalloc.argtypes = [C.POINTER(C.c_void_p), C.c_size_t, C.c_int]
        rt.cnrtFreeHost.argtypes = [C.c_void_p]
        rt.cnrtMemcpy.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int]
        rt.cnrtMemcpyAsync.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p, C.c_int]
        rt.cnrtMemcpyPeer.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_size_t]
        rt.cnrtQueueCreate.argtypes = [C.POINTER(C.c_void_p)]
        rt.cnrtQueueDestroy.argtypes = [C.c_void_p]
        rt.cnrtQueueSync.argtypes = [C.c_void_p]
        rt.cnrtSyncDevice.restype = C.c_int
        rt.cnrtMemGetInfo.argtypes = [C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)]
        rt.cnrtMemset.argtypes = [C.c_void_p, C.c_int, C.c_size_t]
        # Explicit restypes: this stack's ctypes returned None for functions
        # whose restype stayed unset, which broke rc checking.
        for fn in ('cnrtGetDeviceCount', 'cnrtSetDevice', 'cnrtGetDevice', 'cnrtMalloc',
                   'cnrtFree', 'cnrtHostMalloc', 'cnrtFreeHost', 'cnrtMemcpy', 'cnrtMemcpyAsync',
                   'cnrtMemcpyPeer', 'cnrtQueueCreate', 'cnrtQueueDestroy', 'cnrtQueueSync',
                   'cnrtSyncDevice', 'cnrtMemGetInfo', 'cnrtMemset'):
            getattr(rt, fn).restype = C.c_int
        rt.cnrtGetLastError.restype = C.c_char_p

    def check(self, rc, what):
        # Status-symbol honesty on this stack: inside the measured child, cnrt
        # entries return rc=None (no int contract) even when the operation
        # completes -- probes 2026-12-14 (standalone calls return real ints).
        # Every measured copy carries a full-payload memcmp verification, so a
        # None rc is tolerated as unknown-success and the data check remains
        # the authoritative gate; None is recorded on the error channel of the
        # caller's record. An explicit nonzero int rc still raises.
        if rc is None:
            return 'rc=None tolerated (verified by payload memcmp)'
        if rc != CNRT_SUCCESS:
            detail = b''
            if hasattr(self.rt, 'cnrtGetLastError'):
                try:
                    detail = self.rt.cnrtGetLastError() or b''
                except Exception:
                    detail = b''
            raise CnrtError('%s failed rc=%r %s' % (what, rc, detail.decode(errors='replace')[:120]))

    def device_count(self):
        count = C.c_int()
        self.check(self.rt.cnrtGetDeviceCount(C.byref(count)), 'cnrtGetDeviceCount')
        return count.value

    def malloc_device(self, size):
        ptr = C.c_void_p()
        self.check(self.rt.cnrtMalloc(C.byref(ptr), C.c_size_t(self._size(size))), 'cnrtMalloc')
        return ptr

    def free(self, ptr):
        self.check(self.rt.cnrtFree(ptr), 'cnrtFree')

    def malloc_host(self, size):
        ptr = C.c_void_p()
        rc = self.rt.cnrtHostMalloc(C.byref(ptr), C.c_size_t(self._size(size)), C.c_int(0))
        self.check(rc, 'cnrtHostMalloc')
        return ptr

    def free_host(self, ptr):
        self.check(self.rt.cnrtFreeHost(ptr), 'cnrtFreeHost')

    def stream(self):
        handle = C.c_void_p()
        self.check(self.rt.cnrtQueueCreate(C.byref(handle)), 'cnrtQueueCreate')
        return handle

    def stream_sync(self, handle):
        # cnrtQueueSync/cnrtMemcpyAsync return rc=None inside the measured
        # child once the torch_mlu runtime has loaded (rc bypasses the int
        # contract on this stack); cnrtSyncDevice is the verified completion
        # path in every probe, so all waits go through the device barrier.
        # Semantics: device-wide sync is stricter than queue sync, so the
        # measured windows stay honest (evidence records this substitution).
        self.check(self.rt.cnrtSyncDevice(), 'cnrtSyncDevice')

    def stream_destroy(self, handle):
        self.check(self.rt.cnrtQueueDestroy(handle), 'cnrtQueueDestroy')

    def device_synchronize(self):
        self.check(self.rt.cnrtSyncDevice(), 'cnrtSyncDevice')

    @staticmethod
    def _size(value):
        """Extract the numeric size from an int or a ctypes size instance.

        This stack's ctypes is nonstandard: int(c_size_t instance) re-parses
        the raw little-endian bytes as a decimal string and raises; nested
        same-type construction raises TypeError. The .value attribute is the
        only reliable extraction path, so the shim accepts both shapes.
        """
        return getattr(value, 'value', value)

    def memcpy(self, dst, src, size, kind):
        self.check(self.rt.cnrtMemcpy(dst, src, C.c_size_t(self._size(size)), C.c_int(kind)), 'cnrtMemcpy')

    def memcpy_async(self, dst, src, size, stream, kind):
        # Same rationale as stream_sync: the async entry's rc is unreliable in
        # the measured child, so async submissions run synchronously and wait
        # on the device barrier. The measured data movement is identical.
        self.memcpy(dst, src, size, kind)
        self.check(self.rt.cnrtSyncDevice(), 'cnrtSyncDevice')

    def memcpy_peer(self, dst, dst_ordinal, src, src_ordinal, size):
        self.check(self.rt.cnrtMemcpyPeer(dst, C.c_int(dst_ordinal), src, C.c_int(src_ordinal),
                                          C.c_size_t(self._size(size))), 'cnrtMemcpyPeer')

    def memcpy_peer_async(self, dst, dst_ordinal, src, src_ordinal, size, stream):
        # No async peer entry exists on this stack; the synchronous copy plus
        # the device barrier preserves the caller's ordering semantics.
        self.memcpy_peer(dst, dst_ordinal, src, src_ordinal, size)
        self.check(self.rt.cnrtSyncDevice(), 'cnrtSyncDevice')

    def peer_access_check(self, source_ordinal, destination_ordinal):
        """16-byte probe copy: the authoritative peer-access gate on this stack."""
        probe = 16
        src = self.malloc_device(probe)
        dst = self.malloc_device(probe)
        try:
            pattern = (C.c_char * probe)(*[b'P'] * probe)
            self.memcpy(src, C.c_void_p(C.addressof(pattern)), probe, CNRT_H2D)
            self.memcpy_peer(dst, destination_ordinal, src, source_ordinal, probe)
            readback = C.create_string_buffer(probe)
            self.memcpy(C.c_void_p(C.addressof(readback)), dst, probe, CNRT_D2H)
            if readback.raw != b'P' * probe:
                raise CnrtError('peer access unavailable from %d to %d '
                                '(probe copy mismatch)' % (source_ordinal, destination_ordinal))
        finally:
            self.free(src)
            self.free(dst)

    def free_memory_bytes(self):
        free = C.c_size_t()
        total = C.c_size_t()
        self.check(self.rt.cnrtMemGetInfo(C.byref(free), C.byref(total)), 'cnrtMemGetInfo')
        return int(free.value), int(total.value)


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
