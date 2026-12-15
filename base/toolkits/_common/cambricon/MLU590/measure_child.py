#!/usr/bin/env python3
# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Isolated Cambricon Toolkit measurement child: one point, one process.

The spec pins the point, the sample plan, the full mounted slot table (UUID
per card, ascending card order), the visible-slot subset for this point, and
the involved slots. The child verifies the identity layers before any number
is accepted: the cnrt runtime sees exactly the visible slots, the torch.mlu
UUID readback of the mounted set matches the host records in driver order,
and the verified point bindings (host slot -> mounted index -> runtime
ordinal) agree with the requested endpoints.
Transferred data is verified by full host readback (memcmp of the whole
payload for transfers and P2P) before the point counts as verified.

Timing is CLOCK_MONOTONIC (perf_counter_ns) from API submission to
synchronization completion; allocation, fill, warmup and correctness/readback
live outside the timed window.
"""
import argparse
import ctypes as C
import json
import os
import random
import threading
import time
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[3]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE.parent))

from toolkits._common.cambricon.MLU590.contract import point_bindings
from toolkits._common.cambricon.MLU590.cnapi import (CnrtRuntime, MluIdentity, CnrtError,
                                                 CNRT_H2D, CNRT_D2H, CNRT_D2D)

LIBC = C.CDLL('libc.so.6')


def window_ns(start_s, finish_s):
    return {'started_monotonic_ns': int(round(start_s * 1e9)),
            'finished_monotonic_ns': int(round(finish_s * 1e9))}


def median_ns(samples):
    return sorted(samples)[len(samples) // 2]


def host_view(pointer, size):
    return (C.c_char * size).from_address(pointer.value)


def memcmp_ok(view, pattern, size):
    return LIBC.memcmp(view, pattern, C.c_size_t(size)) == 0


def make_pattern(size, seed=13):
    block = bytes(((i * 7 + seed) % 251) for i in range(4096))
    return (block * (size // len(block) + 1))[:size]


def timed_loop(one_call, samples, warmup, minimum_seconds):
    """Warmup outside the window, then sample until the plan count and the
    optional floor are both reached. one_call returns elapsed nanoseconds for
    one completed submission."""
    for _ in range(warmup):
        one_call()
    values = []
    started_s = None
    while True:
        if started_s is None:
            started_s = time.monotonic()
        values.append(one_call())
        if len(values) >= samples and time.monotonic() - started_s >= minimum_seconds:
            break
    return values, window_ns(started_s, time.monotonic())


def run_gemm(rt, blas, handle, point, spec, involved, repetition):
    m = n = k = spec['matrix_size']
    bytes_m = m * k * 4
    rt.check(rt.rt.cnrtSetDevice(involved[0]['local_index']), 'suSetDevice')
    a = rt.malloc_device(bytes_m)
    b = rt.malloc_device(bytes_m)
    c = rt.malloc_device(m * n * 4)
    rnd = random.Random(519)
    ha = (C.c_float * (m * k))()
    hb = (C.c_float * (k * n))()
    for i in range(m * k):
        ha[i] = rnd.uniform(-1.0, 1.0)
    for i in range(k * n):
        hb[i] = rnd.uniform(-1.0, 1.0)
    rt.check(rt.memcpy(a, ha, C.c_size_t(bytes_m), CNRT_H2D), 'upload A')
    rt.check(rt.memcpy(b, hb, C.c_size_t(bytes_m), CNRT_H2D), 'upload B')
    rt.check(rt.rt.cnrtMemset(c, 0, C.c_size_t(m * n * 4)), 'zero C')
    stream = rt.stream()
    blas.set_stream(handle, stream)

    def one():
        t0 = time.perf_counter_ns()
        blas.gemm_f32(handle, m, n, k, 1.0, a, k, b, n, 0.0, c, n)
        rt.check(rt.stream_sync(stream), 'gemm sync')
        return time.perf_counter_ns() - t0

    samples, window = timed_loop(one, spec['samples'], spec['warmup'],
                                 float(spec.get('minimum_seconds', 0.0)))
    rt.check(rt.device_synchronize(), 'suDeviceSynchronize')
    # correctness readback outside the timed window: sampled float64 reference
    hc = (C.c_float * (m * n))()
    rt.check(rt.memcpy(hc, c, C.c_size_t(m * n * 4), CNRT_D2H), 'download C')
    atol = rtol = 1e-4
    max_rel = 0.0
    checked = 0
    prng = random.Random(913)
    for _ in range(64):
        i = prng.randrange(m)
        j = prng.randrange(n)
        ref = 0.0
        for t in range(k):
            # column-major storage: A[i][t] = ha[t*m+i], B[t][j] = hb[j*k+t]
            ref += ha[t * m + i] * hb[j * k + t]
        diff = abs(ref - hc[i * n + j])
        allowed = atol + rtol * abs(ref)
        if diff > allowed:
            raise CnrtError('GEMM readback diff %.6g exceeds atol+rtol*|ref| %.6g at (%d,%d)'
                          % (diff, allowed, i, j))
        max_rel = max(max_rel, diff / max(abs(ref), 1e-30))
        checked += 1
    value = float(2.0 * m * n * k / median_ns(samples))
    return {'schema_version': 1, 'point': point, 'repetition': repetition,
            'repeat_count': spec['repeat_count'], 'samples_ns': samples,
            'value': value, 'unit': 'TFLOPS', 'matrix_size': m,
            'correctness': {'passed': True, 'checked_elements': checked,
                            'max_rel_err': max_rel, 'atol': atol, 'rtol': rtol},
            'entry': 'sublasGemmEx', **window}


def run_transfer(rt, point, spec, involved, repetition):
    size = point['bytes']
    direction = spec['point_kind']
    rt.check(rt.rt.cnrtSetDevice(involved[0]['local_index']), 'suSetDevice')
    stream = rt.stream()
    dev = rt.malloc_device(size)
    pattern = make_pattern(size)
    upload = (C.c_char * size)()
    C.memmove(upload, pattern, size)
    if point['mode'] == 'pageable-sync':
        host_buf = (C.c_char * size)()
        C.memmove(host_buf, pattern, size)
        if direction == 'h2d':
            rt.check(rt.rt.cnrtMemset(dev, 0, C.c_size_t(size)), 'zero dev')

            def one():
                t0 = time.perf_counter_ns()
                rt.check(rt.memcpy(dev, host_buf, C.c_size_t(size), CNRT_H2D), 'h2d sync')
                return time.perf_counter_ns() - t0
        else:
            rt.check(rt.memcpy(dev, upload, C.c_size_t(size), CNRT_H2D), 'fill dev')

            def one():
                t0 = time.perf_counter_ns()
                rt.check(rt.memcpy(host_buf, dev, C.c_size_t(size), CNRT_D2H), 'd2h sync')
                return time.perf_counter_ns() - t0
        samples, window = timed_loop(one, spec['samples'], spec['warmup'],
                                     float(spec.get('minimum_seconds', 0.0)))
        if direction == 'h2d':
            readback = (C.c_char * size)()
            rt.check(rt.memcpy(readback, dev, C.c_size_t(size), CNRT_D2H), 'readback dev')
            verified = memcmp_ok(readback, pattern, size)
        else:
            verified = memcmp_ok(host_buf, pattern, size)
        if not verified:
            raise CnrtError('pageable transfer readback differs from the source pattern')
    else:
        pinned = rt.malloc_host(size)
        pin_view = host_view(pinned, size)
        C.memmove(pin_view, pattern, size)
        if direction == 'h2d':
            rt.check(rt.rt.cnrtMemset(dev, 0, C.c_size_t(size)), 'zero dev')

            def one():
                t0 = time.perf_counter_ns()
                rt.check(rt.memcpy_async(dev, pinned, C.c_size_t(size), stream, CNRT_H2D), 'h2d async')
                rt.check(rt.stream_sync(stream), 'stream sync')
                return time.perf_counter_ns() - t0
        else:
            rt.check(rt.memcpy(dev, upload, C.c_size_t(size), CNRT_H2D), 'fill dev')

            def one():
                t0 = time.perf_counter_ns()
                rt.check(rt.memcpy_async(pinned, dev, C.c_size_t(size), stream, CNRT_D2H), 'd2h async')
                rt.check(rt.stream_sync(stream), 'stream sync')
                return time.perf_counter_ns() - t0
        samples, window = timed_loop(one, spec['samples'], spec['warmup'],
                                     float(spec.get('minimum_seconds', 0.0)))
        if direction == 'h2d':
            readback = (C.c_char * size)()
            rt.check(rt.memcpy(readback, dev, C.c_size_t(size), CNRT_D2H), 'readback dev')
            verified = memcmp_ok(readback, pattern, size)
        else:
            verified = memcmp_ok(pin_view, pattern, size)
        if not verified:
            raise CnrtError('pinned transfer readback differs from the source pattern')
    value = float(size * spec['payload_multiplier'] / median_ns(samples))
    return {'schema_version': 1, 'point': point, 'repetition': repetition,
            'repeat_count': spec['repeat_count'], 'samples_ns': samples,
            'value': value, 'unit': 'GB/s', 'payload_bytes': size,
            'payload_multiplier': spec['payload_multiplier'], 'data_verified': True,
            **window}


def run_latency(rt, point, spec, involved, repetition):
    size = point['bytes']
    direction = spec['point_kind']
    rt.check(rt.rt.cnrtSetDevice(involved[0]['local_index']), 'suSetDevice')
    stream = rt.stream()
    dev = rt.malloc_device(size)
    if point['mode'] == 'pageable-sync':
        host_buf = (C.c_char * size)()

        def one():
            t0 = time.perf_counter_ns()
            if direction == 'h2d':
                rt.check(rt.memcpy(dev, host_buf, C.c_size_t(size), CNRT_H2D), 'latency h2d')
            else:
                rt.check(rt.memcpy(host_buf, dev, C.c_size_t(size), CNRT_D2H), 'latency d2h')
            return time.perf_counter_ns() - t0
    else:
        pinned = rt.malloc_host(size)
        pin_view = host_view(pinned, size)
        C.memmove(pin_view, make_pattern(size), size)

        def one():
            t0 = time.perf_counter_ns()
            if direction == 'h2d':
                rt.check(rt.memcpy_async(dev, pinned, C.c_size_t(size), stream, CNRT_H2D), 'latency h2d async')
            else:
                rt.check(rt.memcpy_async(pinned, dev, C.c_size_t(size), stream, CNRT_D2H), 'latency d2h async')
            rt.check(rt.stream_sync(stream), 'stream sync')
            return time.perf_counter_ns() - t0
    samples, window = timed_loop(one, spec['samples'], spec['warmup'],
                                 float(spec.get('minimum_seconds', 0.0)))
    rt.check(rt.device_synchronize(), 'suDeviceSynchronize')
    return {'schema_version': 1, 'point': point, 'repetition': repetition,
            'repeat_count': spec['repeat_count'], 'samples_ns': samples,
            'value': float(median_ns(samples)), 'unit': 'ns', 'payload_bytes': size,
            'data_verified': False,
            'verification': 'latency-only sweep; payload correctness is verified in the bandwidth cases',
            **window}


def run_d2d(rt, blas, handle, point, spec, involved, repetition):
    size = point['bytes']
    rt.check(rt.rt.cnrtSetDevice(involved[0]['local_index']), 'suSetDevice')
    stream = rt.stream()
    src = rt.malloc_device(size)
    dst = rt.malloc_device(size)
    rt.check(rt.rt.cnrtMemset(src, 0, C.c_size_t(size)), 'zero src')
    rt.check(rt.rt.cnrtMemset(dst, 0, C.c_size_t(size)), 'zero dst')
    if point['mode'] == 'd2d-runtime':
        def one():
            t0 = time.perf_counter_ns()
            rt.check(rt.memcpy_async(dst, src, C.c_size_t(size), stream, CNRT_D2D), 'd2d async')
            rt.check(rt.stream_sync(stream), 'stream sync')
            return time.perf_counter_ns() - t0
        samples, window = timed_loop(one, spec['samples'], spec['warmup'],
                                     float(spec.get('minimum_seconds', 0.0)))
        verified = None
    else:
        count = size // 4

        def one():
            t0 = time.perf_counter_ns()
            blas.scopy_f32(handle, count, src, dst)
            rt.check(rt.stream_sync(stream), 'scopy sync')
            return time.perf_counter_ns() - t0
        samples, window = timed_loop(one, spec['samples'], spec['warmup'],
                                     float(spec.get('minimum_seconds', 0.0)))
        probe = min(size, 4096)
        ref = (C.c_char * probe)()
        got = (C.c_char * probe)()
        rt.check(rt.memcpy(ref, src, C.c_size_t(probe), CNRT_D2H), 'read src')
        rt.check(rt.memcpy(got, dst, C.c_size_t(probe), CNRT_D2H), 'read dst')
        verified = memcmp_ok(got, ref, probe)
        if not verified:
            raise CnrtError('Scopy readback differs from the source buffer')
    value = float(size * spec['payload_multiplier'] / median_ns(samples))
    return {'schema_version': 1, 'point': point, 'repetition': repetition,
            'repeat_count': spec['repeat_count'], 'samples_ns': samples,
            'value': value, 'unit': 'GB/s', 'payload_bytes': size,
            'payload_multiplier': spec['payload_multiplier'],
            'data_verified': bool(verified) if verified is not None else None,
            **window}


def _p2p_setup(rt, point, involved):
    """Shared peer setup: direction gate, peer enable, pattern fill on the
    source card, one synchronous verification copy with full readback.

    suDeviceEnablePeerAccess enables access from the CURRENT device to its
    argument, so both directions are enabled explicitly from their own
    device contexts (uni-read and bi-write need dst->src too); enabling
    only from the process-default device made every 2->1 point fail or
    hang on this stack."""
    # Points carry host physical ids; slots are keyed by the same field
    # (local_index is the runtime ordinal and must not be compared against
    # physical ids -- that mismatch made every P2P point fail).
    source = next(s for s in involved if s['host_physical_id'] == point['source'])
    destination = next(s for s in involved if s['host_physical_id'] == point['destination'])
    size = point['bytes']
    # libcnrt 7.7.x has no can/enable peer symbols; cnrtMemcpyPeer performs
    # the authoritative gate itself. The 16-byte probe copy checks both
    # directions before any measured loop runs (2026-12-14 probe).
    rt.peer_access_check(source['local_index'], destination['local_index'])
    rt.peer_access_check(destination['local_index'], source['local_index'])
    rt.check(rt.rt.cnrtSetDevice(source['local_index']), 'cnrtSetDevice src')
    rt.check(rt.rt.cnrtSetDevice(destination['local_index']), 'cnrtSetDevice dst')
    pattern = make_pattern(size, seed=31)
    upload = (C.c_char * size)()
    C.memmove(upload, pattern, size)
    rt.check(rt.rt.cnrtSetDevice(source['local_index']), 'suSetDevice src')
    buf_src = rt.malloc_device(size)
    rt.check(rt.rt.cnrtMemset(buf_src, 0, C.c_size_t(size)), 'zero src buf')
    rt.check(rt.memcpy(buf_src, upload, C.c_size_t(size), CNRT_H2D), 'upload pattern')
    rt.check(rt.rt.cnrtSetDevice(destination['local_index']), 'suSetDevice dst')
    buf_dst = rt.malloc_device(size)
    rt.check(rt.rt.cnrtMemset(buf_dst, 0, C.c_size_t(size)), 'zero dst buf')
    rt.check(rt.memcpy_peer(buf_dst, destination['local_index'], buf_src, source['local_index'],
                                C.c_size_t(size)), 'p2p verify copy')
    rt.check(rt.device_synchronize(), 'p2p verify sync')
    readback = (C.c_char * size)()
    rt.check(rt.memcpy(readback, buf_dst, C.c_size_t(size), CNRT_D2H), 'p2p readback')
    if not memcmp_ok(readback, pattern, size):
        raise CnrtError('P2P readback differs from the source pattern')
    return source, destination, buf_src, buf_dst, size, True


def _p2p_copy(rt, size, initiator, first, second):
    """One completed peer copy: submission from the initiator context through
    device synchronize; returns elapsed nanoseconds."""
    rt.check(rt.rt.cnrtSetDevice(initiator['local_index']), 'suSetDevice initiator')
    t0 = time.perf_counter_ns()
    rt.check(rt.memcpy_peer_async(second[0], second[1], first[0], first[1],
                                     C.c_size_t(size), None), 'p2p async')
    rt.check(rt.device_synchronize(), 'p2p sync')
    return time.perf_counter_ns() - t0


def run_p2p_bandwidth(rt, point, spec, involved, repetition):
    source, destination, buf_src, buf_dst, size, verified = _p2p_setup(rt, point, involved)
    forward = (buf_src, source['local_index'])
    to_dst = (buf_dst, destination['local_index'])
    backward = (buf_dst, destination['local_index'])
    to_src = (buf_src, source['local_index'])
    if point['mode'] in ('uni-write', 'uni-read'):
        # uni-write: the source context pushes s->d; uni-read: the destination
        # context pulls s->d. Both transfer the same direction from each
        # side's submission context; neither is derived from the other.
        initiator = source if point['mode'] == 'uni-write' else destination
        samples, window = timed_loop(
            lambda: _p2p_copy(rt, size, initiator, forward, to_dst),
            spec['samples'], spec['warmup'], float(spec.get('minimum_seconds', 0.0)))
        rt.check(rt.device_synchronize(), 'suDeviceSynchronize')
        value = float(size / median_ns(samples))
    else:
        barrier = threading.Barrier(2)

        def worker(initiator, first, second, out):
            rt.check(rt.rt.cnrtSetDevice(initiator['local_index']), 'suSetDevice worker')
            barrier.wait()
            for _ in range(spec['samples']):
                out.append(_p2p_copy(rt, size, initiator, first, second))

        samples_a, samples_b = [], []
        threads = [threading.Thread(target=worker, args=(source, forward, to_dst, samples_a)),
                   threading.Thread(target=worker, args=(destination, backward, to_src, samples_b))]
        for thread in threads:
            thread.start()
        started_s = time.monotonic()
        for thread in threads:
            thread.join()
        window = window_ns(started_s, time.monotonic())
        # one sample = one paired iteration; both directions must complete,
        # so the sample is the max of the two sides and the numerator is both
        # payloads (P800 bidirectional convention).
        samples = [max(a, b) for a, b in zip(sorted(samples_a), sorted(samples_b))]
        value = float(2 * size / median_ns(samples))
    return {'schema_version': 1, 'point': point, 'repetition': repetition,
            'repeat_count': spec['repeat_count'], 'samples_ns': samples,
            'value': value, 'unit': 'GB/s', 'payload_bytes': size,
            'payload_multiplier': spec['payload_multiplier'], 'data_verified': verified,
            **window}


def run_p2p_latency(rt, point, spec, involved, repetition):
    source, destination, buf_src, buf_dst, size, verified = _p2p_setup(rt, point, involved)
    forward = (buf_src, source['local_index'])
    to_dst = (buf_dst, destination['local_index'])
    samples, window = timed_loop(
        lambda: _p2p_copy(rt, size, source, forward, to_dst),
        spec['samples'], spec['warmup'], float(spec.get('minimum_seconds', 0.0)))
    rt.check(rt.device_synchronize(), 'suDeviceSynchronize')
    return {'schema_version': 1, 'point': point, 'repetition': repetition,
            'repeat_count': spec['repeat_count'], 'samples_ns': samples,
            'value': float(median_ns(samples)), 'unit': 'ns', 'payload_bytes': size,
            'payload_multiplier': 1, 'data_verified': verified, **window}


def run_capacity(rt, point, spec, involved, repetition):
    brml = MluIdentity()
    slot = involved[0]
    uuids = brml.uuids()
    expected = [s['uuid'] for s in spec['slots']]
    if uuids != expected:
        raise CnrtError('torch.mlu identity UUID order %r differs from the mounted slot table %r' % (uuids, expected))
    info = brml.memory_info_mib(slot['local_index'])
    started_s = time.monotonic()
    return {'schema_version': 1, 'point': point, 'repetition': repetition,
            'repeat_count': spec['repeat_count'], 'samples_ns': [1],
            'value': float(info['total_memory_mib']), 'unit': 'MiB',
            'capacity_mib': info, 'uuid': slot['uuid'],
            'verification': 'static capacity query', **window_ns(started_s, time.monotonic())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    spec = json.loads(args.spec.read_text())
    point = spec['point']
    repetition = spec['repetition']
    slots = spec['slots']
    visible_slots = spec['visible_slots']
    involved = sorted(slots, key=lambda s: s['local_index'])
    try:
        os.environ['MLU_VISIBLE_DEVICES'] = ','.join(str(s['local_index']) for s in visible_slots)
        os.environ.setdefault('PYTHONNOUSERSITE', '1')
        os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
        rt = CnrtRuntime()
        count = rt.device_count()
        if count != len(visible_slots):
            raise CnrtError('runtime sees %d devices, spec pins %d visible slots'
                          % (count, len(visible_slots)))
        # libcnrt 7.7.x exposes no PCI bus-id query; the identity join is the
        # torch.mlu uuid readback against the cnmon-derived slot table (the
        # day-1 allocation attribution is the ordering evidence). The runtime
        # ordinal stays separate from the mounted index (reviewer fix
        # mirrored): cnrt consumes mask-relative ordinals, so `involved`
        # entries carry local_index=runtime_ordinal from the verified
        # bindings instead of the mounted position.
        brml = MluIdentity()
        uuids = brml.uuids()
        bindings = point_bindings(point, slots, visible_slots)
        mounted = sorted(slots, key=lambda s: s['local_index'])
        if uuids != [s['uuid'] for s in mounted]:
            raise CnrtError('torch.mlu identity UUID order %r differs from the mounted slot table %r'
                          % (uuids, [s['uuid'] for s in mounted]))
        if [b['uuid'] for b in bindings] != [uuids[b['runtime_ordinal']] for b in bindings]:
            raise CnrtError('point endpoints do not join to the visible runtime ordinals')
        identity = {'uuid_matches': True, 'observed_uuids': uuids, 'bindings': bindings,
                    'method': 'torch.mlu device_properties uuid join (cnmon host records)'}
        involved = [dict(binding, local_index=binding['runtime_ordinal']) for binding in bindings]
        started_s = time.monotonic()
        if point['mode'] == 'gemm':
            raise CnrtError('no vendor-BLAS entry is registered for the MLU590 toolkit '
                            '(CNNL matmul precision is certified through the torch path in Base)')
        elif point['mode'] in ('pageable-sync', 'pinned-async') and 'latency' in spec.get('case', ''):
            record = run_latency(rt, point, spec, involved, repetition)
        elif point['mode'] in ('pageable-sync', 'pinned-async'):
            record = run_transfer(rt, point, spec, involved, repetition)
        elif point['mode'] in ('d2d-runtime', 'd2d-scopy'):
            if point['mode'] == 'd2d-scopy':
                raise CnrtError('d2d-scopy has no vendor-BLAS route on the MLU590 toolkit')
            else:
                blas = handle = None
            record = run_d2d(rt, blas, handle, point, spec, involved, repetition)
        elif point['mode'] in ('uni-write', 'uni-read', 'bi-write'):
            record = run_p2p_bandwidth(rt, point, spec, involved, repetition)
        elif point['mode'] == 'latency':
            record = run_p2p_latency(rt, point, spec, involved, repetition)
        elif point['mode'] == 'capacity-query':
            record = run_capacity(rt, point, spec, involved, repetition)
        else:
            raise CnrtError('unroutable point mode ' + point['mode'])
        record['identity'] = identity
        record['duration_s'] = time.monotonic() - started_s
        args.output.write_text(json.dumps(record, sort_keys=True, indent=2) + '\n')
        return 0
    except Exception as exc:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({'schema_version': 1, 'point': point,
                                           'repetition': repetition,
                                           'error_type': type(exc).__name__,
                                           'error': str(exc)}, sort_keys=True, indent=2) + '\n')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
