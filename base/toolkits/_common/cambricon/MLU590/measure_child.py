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
are excluded from the per-call durations. The monitoring window includes resets and verification.
"""
import argparse
import ctypes as C
import json
import math
import os
import sys
import threading
import time
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[3]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE.parent))

from toolkits._common.cambricon.MLU590.contract import point_bindings
from toolkits._common.cambricon.MLU590.cnapi import (CnrtRuntime, MluIdentity, CnrtError,
                                                 CNRT_H2D, CNRT_D2H, CNRT_D2D)

LIBC = C.CDLL('libc.so.6')


def memcmp_ok(view, pattern, size):
    return LIBC.memcmp(view, pattern, C.c_size_t(size)) == 0


def make_pattern(size, seed=13):
    block = bytes(((i * 7 + seed) % 251) for i in range(4096))
    return (block * (size // len(block) + 1))[:size]


def timed_loop(one_call, spec, prepare, verify):
    """Verify every completed copy outside its API timer, including both directions."""
    for _ in range(spec['warmup']):
        one_call()
    minimum_ns = math.ceil(float(spec.get('minimum_seconds', 0.0)) * 1e9)
    values = []
    started = time.monotonic_ns()
    while True:
        prepare()
        duration = one_call()
        verify()
        values.append(duration)
        finished = time.monotonic_ns()
        if len(values) >= spec['samples'] and finished - started >= minimum_ns:
            return values, {'started_monotonic_ns': started, 'finished_monotonic_ns': finished}


def _record(point, spec, repetition, samples, window, *, latency=False):
    multiplier = spec['payload_multiplier']
    median_ns = median(samples)
    return {'schema_version': 1, 'point': point, 'repetition': repetition,
            'repeat_count': spec['repeat_count'], 'samples_ns': samples,
            'value': float(median_ns) if latency else point['bytes'] * multiplier / median_ns,
            'unit': 'ns' if latency else 'GB/s', 'payload_bytes': point['bytes'],
            'payload_multiplier': multiplier, 'data_verified': True,
            'verified_samples': len(samples), **window}


# make_pattern uses bytes in [0, 250]. A missed copy leaves a distinguishable
# byte at every unwritten position, even if warmup wrote the right data.
SENTINEL = 255


def _clear_device(rt, ptr, size):
    rt.memset(ptr, SENTINEL, size)
    rt.device_synchronize()


def _verify_device(rt, ptr, pattern, readback):
    size = len(pattern)
    C.memset(readback, SENTINEL, size)
    rt.memcpy(readback, ptr, size, CNRT_D2H)
    if not memcmp_ok(readback, pattern, size):
        raise CnrtError('device readback differs from the source pattern')


def run_transfer(rt, point, spec, involved, repetition):
    """Use identical data verification for bandwidth and latency at every size."""
    size = point['bytes']
    rt.set_device(involved[0]['local_index'])
    dev = rt.malloc_device(size)
    pattern = make_pattern(size)
    pinned = point['mode'] == 'pinned-async'
    host = rt.malloc_host(size) if pinned else (C.c_char * size)()
    if spec['point_kind'] == 'h2d':
        C.memmove(host, pattern, size)
        dst, src, kind = dev, host, CNRT_H2D
        readback = (C.c_char * size)()

        def verify():
            _verify_device(rt, dev, pattern, readback)

        def prepare():
            _clear_device(rt, dev, size)
    else:
        rt.memcpy(dev, pattern, size, CNRT_H2D)
        dst, src, kind = host, dev, CNRT_D2H

        def verify():
            if not memcmp_ok(host, pattern, size):
                raise CnrtError('D2H readback differs from the source pattern')

        def prepare():
            C.memset(host, SENTINEL, size)

    def one():
        t0 = time.perf_counter_ns()
        rt.memcpy(dst, src, size, kind)
        if pinned:
            rt.device_synchronize()
        return time.perf_counter_ns() - t0

    samples, window = timed_loop(one, spec, prepare, verify)
    return _record(point, spec, repetition, samples, window, latency='latency' in spec.get('case', ''))


def run_d2d(rt, point, spec, involved, repetition):
    size = point['bytes']
    rt.set_device(involved[0]['local_index'])
    src = rt.malloc_device(size)
    dst = rt.malloc_device(size)
    pattern = make_pattern(size)
    rt.memcpy(src, pattern, size, CNRT_H2D)

    def one():
        t0 = time.perf_counter_ns()
        rt.memcpy(dst, src, size, CNRT_D2D)
        rt.device_synchronize()
        return time.perf_counter_ns() - t0

    readback = (C.c_char * size)()
    samples, window = timed_loop(one, spec, lambda: _clear_device(rt, dst, size),
                                 lambda: _verify_device(rt, dst, pattern, readback))
    return _record(point, spec, repetition, samples, window)


PeerCopy = namedtuple('PeerCopy', 'source destination src dst pattern')


def _peer_buffers(rt, source, destination, size, seed):
    rt.set_device(source)
    src = rt.malloc_device(size)
    pattern = make_pattern(size, seed)
    rt.memcpy(src, pattern, size, CNRT_H2D)
    rt.set_device(destination)
    dst = rt.malloc_device(size)
    return PeerCopy(source, destination, src, dst, pattern)


def _p2p_copy(rt, copy, initiator, barrier=None):
    rt.set_device(initiator)
    if barrier is not None:
        barrier.wait()
    t0 = time.perf_counter_ns()
    rt.memcpy_peer(copy.dst, copy.destination, copy.src, copy.source, len(copy.pattern))
    rt.device_synchronize()
    return time.perf_counter_ns() - t0


def _paired_loop(rt, forward, reverse, spec, prepare, verify):
    """Start both directions together, retaining correspondence across iterations."""
    barrier = threading.Barrier(2)

    def worker(copy):
        try:
            return _p2p_copy(rt, copy, copy.source, barrier)
        except BaseException:
            # A failed device selection must release a peer already waiting.
            barrier.abort()
            raise

    with ThreadPoolExecutor(max_workers=1) as pool:
        def one():
            pending = pool.submit(worker, reverse)
            try:
                first = worker(forward)
            except threading.BrokenBarrierError:
                pending.result()  # propagate the worker's original exception
                raise
            return max(first, pending.result())

        try:
            return timed_loop(one, spec, prepare, verify)
        finally:
            barrier.abort()


def run_p2p(rt, point, spec, involved, repetition):
    ordinals = {s['host_physical_id']: s['local_index'] for s in involved}
    source, destination = ordinals[point['source']], ordinals[point['destination']]
    size = point['bytes']
    rt.peer_access_check(source, destination)
    rt.peer_access_check(destination, source)
    forward = _peer_buffers(rt, source, destination, size, 31)
    copies = [forward]
    if point['mode'] == 'bi-write':
        # A concurrent writer must never overwrite the opposite reader's input.
        copies.append(_peer_buffers(rt, destination, source, size, 97))

    def prepare():
        for copy in copies:
            rt.set_device(copy.destination)
            _clear_device(rt, copy.dst, size)

    readback = (C.c_char * size)()

    def verify():
        for copy in copies:
            rt.set_device(copy.destination)
            _verify_device(rt, copy.dst, copy.pattern, readback)

    if point['mode'] == 'bi-write':
        samples, window = _paired_loop(rt, forward, copies[1], spec, prepare, verify)
    else:
        initiator = destination if point['mode'] == 'uni-read' else source
        samples, window = timed_loop(lambda: _p2p_copy(rt, forward, initiator), spec, prepare, verify)
    return _record(point, spec, repetition, samples, window, latency=point['mode'] == 'latency')


def run_capacity(rt, point, spec, involved, repetition):
    identity_reader = MluIdentity()
    slot = involved[0]
    uuids = identity_reader.uuids()
    expected = [s['uuid'] for s in spec['visible_slots']]
    if uuids != expected:
        raise CnrtError('torch.mlu identity UUID order %r differs from the visible slot table %r' % (uuids, expected))
    started = time.monotonic_ns()
    info = identity_reader.memory_info_mib(slot['local_index'])
    finished = time.monotonic_ns()
    return {'schema_version': 1, 'point': point, 'repetition': repetition,
            'repeat_count': spec['repeat_count'], 'samples_ns': [1],
            'value': float(info['total_memory_mib']), 'unit': 'MiB',
            'capacity_mib': info, 'uuid': slot['uuid'],
            'verification': 'static capacity query',
            'started_monotonic_ns': started, 'finished_monotonic_ns': finished}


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
        identity_reader = MluIdentity()
        uuids = identity_reader.uuids()
        bindings = point_bindings(point, slots, visible_slots)
        if uuids != [s['uuid'] for s in visible_slots]:
            raise CnrtError('torch.mlu identity UUID order %r differs from the visible slot table %r'
                          % (uuids, [s['uuid'] for s in visible_slots]))
        if [b['uuid'] for b in bindings] != [uuids[b['runtime_ordinal']] for b in bindings]:
            raise CnrtError('point endpoints do not join to the visible runtime ordinals')
        identity = {'uuid_matches': True, 'observed_uuids': uuids, 'bindings': bindings,
                    'method': 'torch.mlu device_properties uuid join (cnmon host records)'}
        involved = [dict(binding, local_index=binding['runtime_ordinal']) for binding in bindings]
        started_s = time.monotonic()
        if point['mode'] == 'gemm':
            raise CnrtError('no vendor-BLAS entry is registered for the MLU590 toolkit '
                            '(CNNL matmul precision is certified through the torch path in Base)')
        elif point['mode'] in ('pageable-sync', 'pinned-async'):
            record = run_transfer(rt, point, spec, involved, repetition)
        elif point['mode'] == 'd2d-runtime':
            record = run_d2d(rt, point, spec, involved, repetition)
        elif point['mode'] in ('uni-write', 'uni-read', 'bi-write', 'latency'):
            record = run_p2p(rt, point, spec, involved, repetition)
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
