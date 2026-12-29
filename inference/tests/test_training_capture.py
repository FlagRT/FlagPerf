# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
# Licensed under the Apache License, Version 2.0.
import importlib.util
import itertools
import json
from pathlib import Path
import tempfile
import unittest

from flagprof.intervals import interval_stats
from flagprof.training import profile, schedule
from flagprof.training.profile_report import _trace, group_report, legacy_report
from flagprof.training.profile_trace import analyze, overlap


def event(name, start, duration, cat='cpu_op', tid=1, **args):
    return dict(name=name, ts=start, dur=duration, cat=cat, tid=tid, pid=1, ph='X', args=args)


class ProfileTables(unittest.TestCase):
    def test_ascend_epoch_flow_and_device_label(self):
        t = '1798533126459600.'
        events = [event('flagprof.update/2', t+'000', '1.000'),
                  event('matmul', t+'012', '0.040'),
                  dict(ph='M', pid=8, name='process_name', args={'name': 'Ascend Hardware'}),
                  dict(ph='M', pid=8, name='process_labels', args={'labels': 'NPU 0'}),
                  dict(ph='s', pid=1, tid=1, cat='async_npu', name='torch_to_npu', id=5, ts=t+'012'),
                  dict(ph='f', pid=8, tid=3, cat='async_npu', name='torch_to_npu', id=5, ts=t+'989'),
                  dict(ph='X', pid=8, tid=3, name='mm', ts=t+'989', dur=0.030,
                       args={'Task Type': 'KERNEL_AICORE'})]
        r = analyze(events, [2], 0)
        self.assertEqual(r['steps'][0]['compute_ns'], 11)
        self.assertEqual(r['operators'][0]['device_work_ns'], 30)
        self.assertEqual(analyze(events, [2], 1)['unverified_device_events'], 1)
        events[4]['ts'] = t+'013'
        self.assertEqual(analyze(events, [2], 0)['operators'][0]['device_events'], 0)

    def test_inference_gap_distribution(self):
        stats = interval_stats([(1, 4), (2, 5), (7, 8)], 0, 12, gaps=True)
        self.assertEqual(stats['union_ns'], 5)
        gaps = stats['blank_segments_ns']
        self.assertEqual((gaps['count'], gaps['median'], gaps['p95']), (3, 2, 4))
        self.assertEqual(interval_stats([], 0, 12, gaps=True)['blank_segments_ns']['mean'], 12)

    def test_stack_encoding_preserves_artifact(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'trace.json'
            data = b'[{"cat":"python_function", "name":"bad\x80\x02", "pid":1}]'
            path.write_bytes(data)
            self.assertEqual(_trace(path)[1], 1)
            self.assertEqual(path.read_bytes(), data)
            path.write_bytes(data.replace(b'python_function', b'cpu_op'))
            with self.assertRaises(UnicodeDecodeError):
                _trace(path)

    def test_interrupted_window_excludes_unfinished_launch(self):
        events = [event('flagprof.update/2', 0, 10), event('a', 2, 1, **{'External id': 1}),
                  event('b', 12, 1, **{'External id': 2}),
                  event('late', 14, 5, 'kernel', device=0, **{'External id': 1}),
                  event('next', 19, 8, 'kernel', device=0, **{'External id': 2})]
        report = analyze(events, [2], 0, partial=True)
        self.assertEqual(report['excluded_partial_events'], 1)
        self.assertEqual(sum(r['device_work_ns'] for r in report['operators']), 5000)

    def test_windows(self):
        plan = schedule(5, 18, 2, 2, 5)
        self.assertEqual([i for i in range(22) if plan.window(i) and plan.window(i)[0] <= i],
                         [5, 6, 10, 11, 15, 16])
        for args in ((0, 0), (1, 3, 2), (2, 10, 1, 3, 3), (True, 4), (0, 5, 0, 0)):
            with self.assertRaises(ValueError):
                schedule(*args)
        self.assertEqual(schedule(1, 6, 0, 3, 4).window(5), (5, 6))

    def test_self_and_async(self):
        kernel = event('matmul', 9, 3, 'kernel', device=0, correlation=17)
        events = [event('flagprof.update/5', 1, 3, 'gpu_user_annotation'),
                  event('flagprof.update/5', 0, 10, 'user_annotation'), event('flagprof.update/6', 10, 4),
                  event('parent', 0, 10), event('other', 2, 2, tid=2),
                  event('child', 1, 3, **{'External id': 3}), event('child', 3, 3),
                  event('launch', 2, 1, 'cuda_runtime', correlation=17, **{'External id': 3}),
                  kernel, kernel, event('ncclAllReduce', 9, 2, 'kernel', device=0),
                  event('matmul', 14, 1, 'kernel', device=0, **{'External id': 3})]
        r = analyze(events, [5, 6], 0)
        ops = {op['name']: op for op in r['operators']}
        self.assertEqual(ops['parent']['cpu_self_ns'], 5000)
        self.assertEqual(ops['child']['calls'], 2)
        self.assertEqual(ops['child']['device_work_ns'], 4000)
        self.assertEqual(ops['[unattributed]']['device_events'], 1)
        self.assertEqual(r['outside_device_work_ns'], 1000)
        self.assertEqual([row['overlap_ns'] for row in r['steps']], [1000, 1000])
        self.assertIsNone(analyze(events, [5, 6], 1)['steps'][0]['comm_ns'])
        with self.assertRaises(ValueError):
            analyze(events, [5], 0)

    def test_interval_union(self):
        stats = overlap(dict(compute=[(0, 6), (4, 8)], comm=[(5, 10)]), 0, 12)
        self.assertEqual([stats[k] for k in ('compute_ns', 'comm_ns', 'overlap_ns', 'hidden_pct',
                                             'overlap_pct', 'exposed_comm_ns')], [8, 5, 3, 60, 25, 2])
        self.assertIsNone(overlap({}, 0, 12)['hidden_pct'])

    def test_legacy(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / 'result.json'
            data = [dict(name='a', calls=3, device_events=8, device_work_ns=1, host_ns=None),
                    dict(name='b', calls=None, device_events=4, device_work_ns=3, host_ns=0)]
            source.write_text(json.dumps({'results': {'perf.op': {'data': data}}}), encoding='utf8')
            rows = legacy_report(source, root)
            self.assertIsNone(rows[0]['cpu_pct'])
            self.assertEqual(rows[1]['device_pct'], 75)
            self.assertIsNone(rows[1]['calls'])

    def test_disabled(self):
        with tempfile.TemporaryDirectory() as td:
            with profile(vendor='cpu', out=td, enabled=False) as p:
                p.step()
            self.assertFalse(list(Path(td).iterdir()))


@unittest.skipUnless(importlib.util.find_spec('torch'), 'needs torch')
class TorchCapture(unittest.TestCase):
    def test_toggle_combinations(self):
        import torch
        for flags in itertools.product([False, True], repeat=3):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as td:
                opts = dict(zip(('record_shapes', 'with_stack', 'profile_memory'), flags))
                with profile(vendor='cpu', out=td, **opts) as p:
                    y = torch.ones(4, requires_grad=True)
                    (y * 2).sum().backward()
                    p.step()
                self.assertEqual(y.grad.tolist(), [2] * 4)
                root = Path(td) / 'rank-0'
                self.assertEqual(json.loads((root / 'manifest.json').read_text())['requested'], opts)
                coverage = json.loads((root / 'summary.json').read_text())['coverage'][0]
                self.assertEqual(set(coverage['observed']), {k for k in opts if opts[k]})
                self.assertTrue(json.loads((root / 'operators.json').read_text()))

    def test_schedule_group(self):
        import torch
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rank in range(2):
                with profile(out=td, vendor='cpu', rank=rank, world_size=2, group_id='test',
                             schedule=schedule(5, 18, 2, 2, 5)) as p:
                    for i in range(18):
                        torch.ones(3).sum()
                        p.step()
                if rank == 0:
                    with self.assertRaisesRegex(ValueError, 'missing'):
                        group_report(root)
            self.assertEqual([r['step'] for r in group_report(root) if r['rank'] == 1],
                             [5, 6, 10, 11, 15, 16])
            manifest = root / 'rank-1/manifest.json'
            meta = json.loads(manifest.read_text())
            meta['attempt'] = 'retry'
            manifest.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, 'attempt'):
                group_report(root)

    def test_partial_and_cleanup(self):
        import torch
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with self.assertRaisesRegex(RuntimeError, 'original'):
                with profile(vendor='cpu', out=root / 'bad'):
                    raise RuntimeError('original')
            with profile(vendor='cpu', out=root / 'cut', schedule=schedule(0, 4)) as p:
                torch.ones(2)
                p.step()
            with profile(vendor='cpu', out=root / 'resume', schedule=schedule(2, 7, 1, 2, 3), initial_step=2) as p:
                for i in range(5):
                    torch.ones(2)
                    p.step()
            for name, state in [('bad', 'failed'), ('cut', 'partial'), ('resume', 'partial')]:
                meta = json.loads((root / name / 'rank-0/manifest.json').read_text())
                self.assertEqual(meta['state'], state)
