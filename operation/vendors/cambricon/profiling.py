# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Diagnostic-only profiling boundary for the Cambricon candidate stack.

No vendor counter CLI exists on this stack; torch_mlu 1.32.2 emits real
kineto kernel rows for PrivateUse1 (probed 2026-12-14), so ``--profiling
timeline`` records honest capture evidence, while counter-level
``--profiling full`` returns not-supported. The collector records that
boundary explicitly; it never fabricates device counters from CPU events.
"""
from runtime.evidence import write


def target_window(adapter, root, task, call):
    adapter.synchronize()
    call()
    adapter.synchronize()
    write(root / 'profile-target.json', {
        'status': 'not-supported',
        'reason': 'no device counter path on torch_mlu PrivateUse1 (no vendor counter CLI equivalent); '
                  'the target call executed once and its '
                  'failure would have surfaced here',
        'device': str(adapter.device),
        'boundary': 'execution without counters; not a performance or routing evidence source'})


def collect(root, task):
    write(root / 'profiling.json', {
        'status': 'not-supported',
        'reason': 'vendor collector unavailable on the Cambricon candidate stack: '
                  'the operator contract does not certify kernel-level attribution on mlu and the image '
                  'ships no counter tool',
        'boundary': 'CPU ATen traces from the trace phase remain available as diagnostics'})
