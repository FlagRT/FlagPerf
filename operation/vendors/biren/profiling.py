"""Diagnostic-only profiling boundary for the Biren candidate stack.

No Asight-equivalent counter tool and no kineto device events exist on
torch-br 1.8.7.20800 for PrivateUse1, so neither ``--profiling timeline`` nor
``--profiling full`` can produce device evidence. The collector records that
boundary explicitly; it never fabricates device counters from CPU events.
"""
from runtime.evidence import write


def target_window(adapter, root, task, call):
    adapter.synchronize()
    call()
    adapter.synchronize()
    write(root / 'profile-target.json', {
        'status': 'not-supported',
        'reason': 'no device counter path on torch-br PrivateUse1 (no Asight equivalent, '
                  'no kineto device events); the target call executed once and its '
                  'failure would have surfaced here',
        'device': str(adapter.device),
        'boundary': 'execution without counters; not a performance or routing evidence source'})


def collect(root, task):
    write(root / 'profiling.json', {
        'status': 'not-supported',
        'reason': 'vendor collector unavailable on the Biren candidate stack: '
                  'torch-br does not emit kineto device events for supa and the image '
                  'ships no counter tool',
        'boundary': 'CPU ATen traces from the trace phase remain available as diagnostics'})
