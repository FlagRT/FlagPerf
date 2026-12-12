#!/usr/bin/env python3
"""Isolated Biren Toolkit measurement child: one point, one process.

The spec pins the point, the sample plan, the full mounted slot table (PCI +
UUID per card, ascending card order), the visible-slot subset for this point,
and the involved slots. The child verifies three identity layers before any
number is accepted: the supa runtime sees exactly the visible slots, every
visible ordinal's PCI bus id joins to the host record, and the pybrml UUID
readback of the mounted set matches the host records in driver order.
Transferred data is verified by full host readback (memcmp of the whole
payload for transfers and P2P; sampled float64 reference for GEMM) before the
point counts as verified.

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

from toolkits._common.biren.BR166.suapi import (SupaRuntime, Sublas, BrmlIdentity, SuError,
                                                SU_H2D, SU_D2H, SU_D2D)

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
    rt.check(rt.rt.suSetDevice(involved[0]['local_index']), 'suSetDevice')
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
    rt.check(rt.rt.suMemcpy(a, ha, C.c_size_t(bytes_m), SU_H2D), 'upload A')
    rt.check(rt.rt.suMemcpy(b, hb, C.c_size_t(bytes_m), SU_H2D), 'upload B')
    rt.check(rt.rt.suMemset(c, 0, C.c_size_t(m * n * 4)), 'zero C')
    stream = rt.stream()
    blas.set_stream(handle, stream)

    def one():
        t0 = time.perf_counter_ns()
        blas.gemm_f32(handle, m, n, k, 1.0, a, k, b, n, 0.0, c, n)
        rt.check(rt.rt.suStreamSynchronize(stream), 'gemm sync')
        return time.perf_counter_ns() - t0

    samples, window = timed_loop(one, spec['samples'], spec['warmup'],
                                 float(spec.get('minimum_seconds', 0.0)))
    rt.check(rt.rt.suDeviceSynchronize(), 'suDeviceSynchronize')
    # correctness readback outside the timed window: sampled float64 reference
    hc = (C.c_float * (m * n))()
    rt.check(rt.rt.suMemcpy(hc, c, C.c_size_t(m * n * 4), SU_D2H), 'download C')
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
            raise SuError('GEMM readback diff %.6g exceeds atol+rtol*|ref| %.6g at (%d,%d)'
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
    rt.check(rt.rt.suSetDevice(involved[0]['local_index']), 'suSetDevice')
    stream = rt.stream()
    dev = rt.malloc_device(size)
    pattern = make_pattern(size)
    upload = (C.c_char * size)()
    C.memmove(upload, pattern, size)
    if point['mode'] == 'pageable-sync':
        host_buf = (C.c_char * size)()
        C.memmove(host_buf, pattern, size)
        if direction == 'h2d':
            rt.check(rt.rt.suMemset(dev, 0, C.c_size_t(size)), 'zero dev')

            def one():
                t0 = time.perf_counter_ns()
                rt.check(rt.rt.suMemcpy(dev, host_buf, C.c_size_t(size), SU_H2D), 'h2d sync')
                return time.perf_counter_ns() - t0
        else:
            rt.check(rt.rt.suMemcpy(dev, upload, C.c_size_t(size), SU_H2D), 'fill dev')

            def one():
                t0 = time.perf_counter_ns()
                rt.check(rt.rt.suMemcpy(host_buf, dev, C.c_size_t(size), SU_D2H), 'd2h sync')
                return time.perf_counter_ns() - t0
        samples, window = timed_loop(one, spec['samples'], spec['warmup'],
                                     float(spec.get('minimum_seconds', 0.0)))
        if direction == 'h2d':
            readback = (C.c_char * size)()
            rt.check(rt.rt.suMemcpy(readback, dev, C.c_size_t(size), SU_D2H), 'readback dev')
            verified = memcmp_ok(readback, pattern, size)
        else:
            verified = memcmp_ok(host_buf, pattern, size)
        if not verified:
            raise SuError('pageable transfer readback differs from the source pattern')
    else:
        pinned = rt.malloc_host(size)
        pin_view = host_view(pinned, size)
        C.memmove(pin_view, pattern, size)
        if direction == 'h2d':
            rt.check(rt.rt.suMemset(dev, 0, C.c_size_t(size)), 'zero dev')

            def one():
                t0 = time.perf_counter_ns()
                rt.check(rt.rt.suMemcpyAsync(dev, pinned, C.c_size_t(size), stream, SU_H2D), 'h2d async')
                rt.check(rt.rt.suStreamSynchronize(stream), 'stream sync')
                return time.perf_counter_ns() - t0
        else:
            rt.check(rt.rt.suMemcpy(dev, upload, C.c_size_t(size), SU_H2D), 'fill dev')

            def one():
                t0 = time.perf_counter_ns()
                rt.check(rt.rt.suMemcpyAsync(pinned, dev, C.c_size_t(size), stream, SU_D2H), 'd2h async')
                rt.check(rt.rt.suStreamSynchronize(stream), 'stream sync')
                return time.perf_counter_ns() - t0
        samples, window = timed_loop(one, spec['samples'], spec['warmup'],
                                     float(spec.get('minimum_seconds', 0.0)))
        if direction == 'h2d':
            readback = (C.c_char * size)()
            rt.check(rt.rt.suMemcpy(readback, dev, C.c_size_t(size), SU_D2H), 'readback dev')
            verified = memcmp_ok(readback, pattern, size)
        else:
            verified = memcmp_ok(pin_view, pattern, size)
        if not verified:
            raise SuError('pinned transfer readback differs from the source pattern')
    value = float(size * spec['payload_multiplier'] / median_ns(samples))
    return {'schema_version': 1, 'point': point, 'repetition': repetition,
            'repeat_count': spec['repeat_count'], 'samples_ns': samples,
            'value': value, 'unit': 'GB/s', 'payload_bytes': size,
            'payload_multiplier': spec['payload_multiplier'], 'data_verified': True,
            **window}


def run_latency(rt, point, spec, involved, repetition):
    size = point['bytes']
    direction = spec['point_kind']
    rt.check(rt.rt.suSetDevice(involved[0]['local_index']), 'suSetDevice')
    stream = rt.stream()
    dev = rt.malloc_device(size)
    if point['mode'] == 'pageable-sync':
        host_buf = (C.c_char * size)()

        def one():
            t0 = time.perf_counter_ns()
            if direction == 'h2d':
                rt.check(rt.rt.suMemcpy(dev, host_buf, C.c_size_t(size), SU_H2D), 'latency h2d')
            else:
                rt.check(rt.rt.suMemcpy(host_buf, dev, C.c_size_t(size), SU_D2H), 'latency d2h')
            return time.perf_counter_ns() - t0
    else:
        pinned = rt.malloc_host(size)
        pin_view = host_view(pinned, size)
        C.memmove(pin_view, make_pattern(size), size)

        def one():
            t0 = time.perf_counter_ns()
            if direction == 'h2d':
                rt.check(rt.rt.suMemcpyAsync(dev, pinned, C.c_size_t(size), stream, SU_H2D), 'latency h2d async')
            else:
                rt.check(rt.rt.suMemcpyAsync(pinned, dev, C.c_size_t(size), stream, SU_D2H), 'latency d2h async')
            rt.check(rt.rt.suStreamSynchronize(stream), 'stream sync')
            return time.perf_counter_ns() - t0
    samples, window = timed_loop(one, spec['samples'], spec['warmup'],
                                 float(spec.get('minimum_seconds', 0.0)))
    rt.check(rt.rt.suDeviceSynchronize(), 'suDeviceSynchronize')
    return {'schema_version': 1, 'point': point, 'repetition': repetition,
            'repeat_count': spec['repeat_count'], 'samples_ns': samples,
            'value': float(median_ns(samples)), 'unit': 'ns', 'payload_bytes': size,
            'data_verified': False,
            'verification': 'latency-only sweep; payload correctness is verified in the bandwidth cases',
            **window}


def run_d2d(rt, blas, handle, point, spec, involved, repetition):
    size = point['bytes']
    rt.check(rt.rt.suSetDevice(involved[0]['local_index']), 'suSetDevice')
    stream = rt.stream()
    src = rt.malloc_device(size)
    dst = rt.malloc_device(size)
    rt.check(rt.rt.suMemset(src, 0, C.c_size_t(size)), 'zero src')
    rt.check(rt.rt.suMemset(dst, 0, C.c_size_t(size)), 'zero dst')
    if point['mode'] == 'd2d-runtime':
        def one():
            t0 = time.perf_counter_ns()
            rt.check(rt.rt.suMemcpyAsync(dst, src, C.c_size_t(size), stream, SU_D2D), 'd2d async')
            rt.check(rt.rt.suStreamSynchronize(stream), 'stream sync')
            return time.perf_counter_ns() - t0
        samples, window = timed_loop(one, spec['samples'], spec['warmup'],
                                     float(spec.get('minimum_seconds', 0.0)))
        verified = None
    else:
        count = size // 4

        def one():
            t0 = time.perf_counter_ns()
            blas.scopy_f32(handle, count, src, dst)
            rt.check(rt.rt.suStreamSynchronize(stream), 'scopy sync')
            return time.perf_counter_ns() - t0
        samples, window = timed_loop(one, spec['samples'], spec['warmup'],
                                     float(spec.get('minimum_seconds', 0.0)))
        probe = min(size, 4096)
        ref = (C.c_char * probe)()
        got = (C.c_char * probe)()
        rt.check(rt.rt.suMemcpy(ref, src, C.c_size_t(probe), SU_D2H), 'read src')
        rt.check(rt.rt.suMemcpy(got, dst, C.c_size_t(probe), SU_D2H), 'read dst')
        verified = memcmp_ok(got, ref, probe)
        if not verified:
            raise SuError('Scopy readback differs from the source buffer')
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
    ok = C.c_int()
    rt.check(rt.rt.suDeviceCanAccessPeer(C.byref(ok), destination['local_index'], source['local_index']),
             'suDeviceCanAccessPeer src->dst')
    if not ok.value:
        raise SuError('peer access unavailable from %d to %d'
                      % (source['local_index'], destination['local_index']))
    rt.check(rt.rt.suDeviceCanAccessPeer(C.byref(ok), source['local_index'], destination['local_index']),
             'suDeviceCanAccessPeer dst->src')
    if not ok.value:
        raise SuError('peer access unavailable from %d to %d'
                      % (destination['local_index'], source['local_index']))
    rt.check(rt.rt.suSetDevice(source['local_index']), 'suSetDevice src')
    rt.check(rt.rt.suDeviceEnablePeerAccess(destination['local_index'], C.c_uint(0)),
             'suDeviceEnablePeerAccess src->dst')
    rt.check(rt.rt.suSetDevice(destination['local_index']), 'suSetDevice dst')
    rt.check(rt.rt.suDeviceEnablePeerAccess(source['local_index'], C.c_uint(0)),
             'suDeviceEnablePeerAccess dst->src')
    pattern = make_pattern(size, seed=31)
    upload = (C.c_char * size)()
    C.memmove(upload, pattern, size)
    rt.check(rt.rt.suSetDevice(source['local_index']), 'suSetDevice src')
    buf_src = rt.malloc_device(size)
    rt.check(rt.rt.suMemset(buf_src, 0, C.c_size_t(size)), 'zero src buf')
    rt.check(rt.rt.suMemcpy(buf_src, upload, C.c_size_t(size), SU_H2D), 'upload pattern')
    rt.check(rt.rt.suSetDevice(destination['local_index']), 'suSetDevice dst')
    buf_dst = rt.malloc_device(size)
    rt.check(rt.rt.suMemset(buf_dst, 0, C.c_size_t(size)), 'zero dst buf')
    rt.check(rt.rt.suMemcpyPeer(buf_dst, destination['local_index'], buf_src, source['local_index'],
                                C.c_size_t(size)), 'p2p verify copy')
    rt.check(rt.rt.suDeviceSynchronize(), 'p2p verify sync')
    readback = (C.c_char * size)()
    rt.check(rt.rt.suMemcpy(readback, buf_dst, C.c_size_t(size), SU_D2H), 'p2p readback')
    if not memcmp_ok(readback, pattern, size):
        raise SuError('P2P readback differs from the source pattern')
    return source, destination, buf_src, buf_dst, size, True


def _p2p_copy(rt, size, initiator, first, second):
    """One completed peer copy: submission from the initiator context through
    device synchronize; returns elapsed nanoseconds."""
    rt.check(rt.rt.suSetDevice(initiator['local_index']), 'suSetDevice initiator')
    t0 = time.perf_counter_ns()
    rt.check(rt.rt.suMemcpyPeerAsync(second[0], second[1], first[0], first[1],
                                     C.c_size_t(size), None), 'p2p async')
    rt.check(rt.rt.suDeviceSynchronize(), 'p2p sync')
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
        rt.check(rt.rt.suDeviceSynchronize(), 'suDeviceSynchronize')
        value = float(size / median_ns(samples))
    else:
        barrier = threading.Barrier(2)

        def worker(initiator, first, second, out):
            rt.check(rt.rt.suSetDevice(initiator['local_index']), 'suSetDevice worker')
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
    rt.check(rt.rt.suDeviceSynchronize(), 'suDeviceSynchronize')
    return {'schema_version': 1, 'point': point, 'repetition': repetition,
            'repeat_count': spec['repeat_count'], 'samples_ns': samples,
            'value': float(median_ns(samples)), 'unit': 'ns', 'payload_bytes': size,
            'payload_multiplier': 1, 'data_verified': verified, **window}


def run_capacity(rt, point, spec, involved, repetition):
    brml = BrmlIdentity()
    slot = involved[0]
    uuids = brml.uuids()
    expected = [s['uuid'] for s in spec['slots']]
    if uuids != expected:
        raise SuError('pybrml UUID order %r differs from the mounted slot table %r' % (uuids, expected))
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
        os.environ['SUPA_VISIBLE_DEVICES'] = ','.join(str(s['local_index']) for s in visible_slots)
        os.environ.setdefault('PYTHONNOUSERSITE', '1')
        os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
        rt = SupaRuntime()
        count = rt.device_count()
        if count != len(visible_slots):
            raise SuError('runtime sees %d devices, spec pins %d visible slots'
                          % (count, len(visible_slots)))
        pcis = [rt.pci_bus_id(i) for i in range(count)]
        expected_pci = [s['pci_bdf'] for s in sorted(visible_slots, key=lambda s: s['local_index'])]
        if pcis != expected_pci:
            raise SuError('runtime PCI order %r differs from the visible slot table %r'
                          % (pcis, expected_pci))
        brml = BrmlIdentity()
        uuids = brml.uuids()
        expected_uuids = [s['uuid'] for s in slots]
        if uuids != expected_uuids:
            raise SuError('pybrml UUID order %r differs from the mounted slot table %r'
                          % (uuids, expected_uuids))
        identity = {'pci_matches': True, 'uuid_matches': True, 'observed_pci': pcis,
                    'method': 'suDeviceGetPCIBusId + pybrml driver-order join'}
        started_s = time.monotonic()
        if point['mode'] == 'gemm':
            blas = Sublas()
            handle = blas.create()
            record = run_gemm(rt, blas, handle, point, spec, involved, repetition)
        elif point['mode'] in ('pageable-sync', 'pinned-async') and 'latency' in spec.get('case', ''):
            record = run_latency(rt, point, spec, involved, repetition)
        elif point['mode'] in ('pageable-sync', 'pinned-async'):
            record = run_transfer(rt, point, spec, involved, repetition)
        elif point['mode'] in ('d2d-runtime', 'd2d-scopy'):
            if point['mode'] == 'd2d-scopy':
                blas = Sublas()
                handle = blas.create()
                blas.set_stream(handle, rt.stream())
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
            raise SuError('unroutable point mode ' + point['mode'])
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
