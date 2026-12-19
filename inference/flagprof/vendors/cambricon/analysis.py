# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Cambricon kernel projection; torch_mlu emits real kineto kernel rows.

Cambricon captures carry genuine device kernel rows (cat='kernel' with MLU
kernel names, plus privateuse1_runtime and ac2g links — probed 2026-12-14),
so the device-category projection classifies them alongside the shared
NVIDIA activity projection. The clock
block keeps the official-export boundary (no device synchronization error
bound is claimable without device rows).
"""
from flagprof.vendors.nvidia.analysis import activity as kineto_activity


def activity(event, context, label):
    result = kineto_activity(event, context, label)
    return result


def clock(directory, capture):
    collector = capture.get('metadata', {}).get('identities', {}).get('collector', {})
    evidence = collector.get('evidence', {})
    bases = {o['trace_metadata']['baseTimeNanoseconds'] for o in evidence.get('observations', [])
             if type(o.get('trace_metadata', {}).get('baseTimeNanoseconds')) is int}
    sources = [dict(path='sealed-trace/data/trace.json', sha256=capture['trace']['sha256'])]
    return dict(status='available', clock_valid=False, source_domain='official_export_ns',
                transform_status='not_required', transform_applied=False,
                export_already_transformed=True, alignment_status='official_export_internal',
                project_host_alignment='unavailable', uncertainty_ns=None,
                uncertainty_status='unavailable',
                reason='device rows recorded from the observed kineto trace; device synchronization '
                       'error bound remains unknown',
                sources=sources, project_transforms=[])
