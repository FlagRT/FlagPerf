# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Regression tests for final-mode each-window defaults, module-scope fallback,
cross-precision Oracle alignment/replay status, and Kunlunxin comm hint."""
from pathlib import Path
import hashlib
import json
import struct
import tempfile
import unittest

from flagprof.analyzers.device import make_perf_device
from flagprof.analyzers.workspace import Workspace
from flagprof.context import Context
from flagprof.offline import pipeline
from flagprof.offline.project import calls_from
from flagprof.probes.config import resolve
from flagprof.report import generate, generate_oracle
from flagprof.store import StoreView, Writer, create_run, finalize
from flagprof.vendors.prepare import prepare_import


class P800InferenceImprovementsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_final_each_window_defaults_and_context_unbounded(self):
        _, final_opts = resolve('perf', {'dispatch': 'each-window'}, capture_mode='final')
        self.assertEqual(final_opts['each_start'], 0)
        self.assertIsNone(final_opts['each_count'])

        _, explicit_opts = resolve('perf', {'dispatch': 'each-window', 'each_start': 2, 'each_count': 3},
                                   capture_mode='final')
        self.assertEqual(explicit_opts['each_start'], 2)
        self.assertEqual(explicit_opts['each_count'], 3)

        _, windowed_opts = resolve('perf', {'dispatch': 'each-window'}, capture_mode='windowed')
        self.assertEqual(windowed_opts['each_start'], 1)
        self.assertEqual(windowed_opts['each_count'], 1)

        run = create_run(self.root / 'ctx-run')
        with Writer(run) as writer:
            ctx = Context(writer)
            self.assertEqual([ctx.begin_forward(0, None)['each'] for _ in range(4)], [True, True, True, True])
            self.assertFalse(ctx.begin_forward(-1, 0)['each'])

    def test_module_scope_fallback_links_unwrapped_kernels_in_both_importers(self):
        collection = create_run(self.root / 'collection')
        state_path = collection / 'attachments/a1/state.json'
        state_path.parent.mkdir(parents=True)
        state_path.write_text(json.dumps(dict(
            id='a1', status='closed', effective_config=dict(dispatch='each-window', layers='all')
        )))
        with Writer(collection) as writer:
            from flagprof.store.sig import compute_sid
            sid = compute_sid('aten::add', 'Tensor', 'in', [])
            osid = compute_sid('aten::add', 'Tensor', 'out', [])
            writer.register_signature(dict(name='aten::add', overload='Tensor', role='in', tree=[], sid=sid))
            writer.register_signature(dict(name='aten::add', overload='Tensor', role='out', tree=[], sid=osid))
            writer.emit(dict(t='span', ph='x', cat='module', name='<root>', corr=10,
                             attrs=dict(phase='measure'), ts=1000, dur=9000))
            writer.emit(dict(t='span', ph='x', cat='module', name='<root>.layers.0.self_attn', corr=11,
                             parent=10, attrs={}, ts=2000, dur=6000))
            writer.emit(dict(t='op', sid=sid, osid=osid, corr=20, scope=11,
                             ts=2100, dur=500, fw='torch', dev='cuda:0'))
        finalize(collection)
        manifest = json.loads((collection / 'manifest.json').read_text())
        calls = calls_from(collection, manifest['run_id'])
        markers = {c['marker']: c for c in calls}
        self.assertIn('flagprof::op#20', markers)
        self.assertEqual(markers['flagprof::mod#10']['scope_kind'], 'module')
        self.assertEqual(markers['flagprof::mod#11']['parent'], 10)

        trace_events = [
            dict(ph='X', cat='user_annotation', name='flagprof::mod#10', pid=1, tid=1, ts=100, dur=900),
            # Equal start/end bounds with parent to exercise structural-ancestor disambiguation.
            dict(ph='X', cat='user_annotation', name='flagprof::mod#11', pid=1, tid=1, ts=100, dur=900),
            dict(ph='X', cat='user_annotation', name='flagprof::op#20', pid=1, tid=1, ts=200, dur=100),
            dict(ph='X', cat='cuda_runtime', name='cudaLaunchKernel', pid=1, tid=1, ts=220, dur=20,
                 args=dict(correlation=101)),
            dict(ph='X', cat='cpu_op', name='LinearFunction', pid=1, tid=1, ts=400, dur=100),
            dict(ph='X', cat='cuda_runtime', name='cudaLaunchKernel', pid=1, tid=1, ts=420, dur=20,
                 args=dict(correlation=102)),
            dict(ph='X', cat='kernel', name='add_kernel', pid=0, tid=7, ts=230, dur=50,
                 args=dict(device=0, stream=7, correlation=101)),
            dict(ph='X', cat='kernel', name='cast_te', pid=0, tid=7, ts=430, dur=80,
                 args=dict(device=0, stream=7, correlation=102)),
        ]
        trace_path = self.root / 'trace.json'
        trace_path.write_text(json.dumps(dict(traceEvents=trace_events)))

        # In-memory importer path.
        mem = prepare_import(trace_path, vendor='kunlunxin', calls=calls, marker_prefix='flagprof::op#')
        by_name = {e['name']: e for e in mem.events}
        self.assertEqual(by_name['add_kernel']['link']['corr'], 20)
        self.assertIn('cuda.same_thread', by_name['add_kernel']['link']['via'])
        self.assertEqual(by_name['cast_te']['link']['status'], 'linked')
        self.assertEqual(by_name['cast_te']['link']['corr'], 11)
        self.assertIn('cuda.module_scope', by_name['cast_te']['link']['via'])

        # Offline disk pipeline + analyzer report path.
        prep = pipeline.prepare(trace_path, self.root / 'prep', vendor='kunlunxin',
                                calls=calls, marker_prefix='flagprof::op#')
        combined = create_run(self.root / 'combined')
        cstate = combined / 'attachments/a1/state.json'
        cstate.parent.mkdir(parents=True)
        cstate.write_text(json.dumps(dict(
            id='a1', status='closed', effective_config=dict(dispatch='each-window', layers='all')
        )))
        with Writer(combined) as writer:
            writer.register_signature(dict(name='aten::add', overload='Tensor', role='in', tree=[], sid=sid))
            writer.register_signature(dict(name='aten::add', overload='Tensor', role='out', tree=[], sid=osid))
            writer.emit(dict(t='span', ph='x', cat='module', name='<root>', corr=10,
                             attrs=dict(phase='measure'), ts=1000, dur=9000))
            writer.emit(dict(t='span', ph='x', cat='module', name='<root>.layers.0.self_attn', corr=11,
                             parent=10, attrs={}, ts=2000, dur=6000))
            writer.emit(dict(t='op', sid=sid, osid=osid, corr=20, scope=11,
                             ts=2100, dur=500, fw='torch', dev='cuda:0'))
            imported = pipeline.import_prepared(trace_path, writer, prep, vendor='kunlunxin', calls_supplied=True)
        finalize(combined)
        self.assertEqual(imported['status'], 'complete')
        report_dir = self.root / 'perf-report'
        generate(combined, report_dir)
        doc = json.loads((report_dir / 'result.json').read_text())
        dev_cov = doc['results']['perf.device']['coverage']['totals']
        self.assertEqual(dev_cov['events'], 2)
        self.assertEqual(dev_cov['linked'], 2)
        self.assertEqual(dev_cov['project_resolved'], 2)
        self.assertAlmostEqual(dev_cov['project_resolved_ratio'], 1.0)
        layers = {r['name']: r for r in doc['results']['perf.layer']['data']}
        self.assertEqual(layers['<root>.layers.0.self_attn']['device_work_ns'], 130000)
        self.assertEqual(layers['<root>']['device_work_ns'], 130000)

    def test_cross_precision_oracle_cast_noop_producer_and_replay_status(self):
        def make_store(label, dtype_name):
            run = create_run(self.root / label)
            ident = dict(
                model_files={'model.safetensors': 'abc'},
                oracle_id='shared-id',
                inputs_sha256='inp-sha',
                samples=['0'],
                batches=[[1, 2]],
                dtype=dtype_name,
                attention='eager',
                pooling='mean',
                boundaries=[],
                probe_alg='p4v1',
                device='cuda:0',
                software={'torch': '2.9.0'},
                numerics={'mode': 'reference'},
                flaggems='off',
                include=None,
            )
            state_path = run / 'attachments/a/state.json'
            state_path.parent.mkdir(parents=True)
            state_path.write_text(json.dumps(dict(id='a', status='closed', oracle_identity=ident,
                                                  effective_config=dict(tensor_blob='all'))))
            def emit_tensor(writer, ck, role, boundary, dtype, vals, sid=None, src=None, cfg=None):
                if dtype == 'torch.float32':
                    raw = struct.pack('<' + str(len(vals)) + 'f', *vals)
                    fmt = 'raw-le:float32:[2]'
                else:
                    bits = [struct.unpack('<I', struct.pack('<f', v))[0] >> 16 for v in vals]
                    raw = struct.pack('<' + str(len(bits)) + 'H', *bits)
                    fmt = 'raw-le:bfloat16:[2]'
                fname = ck.replace('#', '_').replace(':', '_').replace('/', '_') + '.bin'
                p = run / 'blobs' / fname
                p.write_bytes(raw)
                dig = 'sha256:' + hashlib.sha256(raw).hexdigest()
                ev = dict(t='tensor', role=role, call_key=ck, boundary=boundary, shape=[2], dtype=dtype,
                          stats={}, chunks=[], probe=list(vals), probe_alg='p4v1', digest=dig,
                          blob=dict(path='blobs/' + fname, offset=0, nbytes=len(raw), hash=dig, fmt=fmt),
                          ext=dict(call_config=cfg) if cfg is not None else {})
                if sid:
                    ev['sid'] = sid
                if src is not None:
                    ev['src'] = src
                writer.emit(ev)

            tdtype = 'torch.' + dtype_name
            from flagprof.store.sig import compute_sid
            sid_to = compute_sid('aten::to', 'dtype', 'in', [])
            sid_add = compute_sid('aten::add', 'Tensor', 'in', [])
            with Writer(run) as writer:
                writer.register_signature(dict(name='aten::to', overload='dtype', role='in', tree=[], sid=sid_to))
                writer.register_signature(dict(name='aten::add', overload='Tensor', role='in', tree=[], sid=sid_add))
                # Layer input
                emit_tensor(writer, '<root>.layers.0#0#in/0#0', 'in', 'in/0', tdtype, [1.0, 2.0])
                # RMSNorm upcast to fp32 (no-op on fp32 ref, real cast on bf16 cmp)
                cfg_up = [
                    dict(name='self', value=[dict(p='0', k='tensor', shape=[2], dtype=tdtype, layout='torch.strided', contiguous=True)]),
                    dict(name='dtype', value=[dict(p='0', k='dtype', v='torch.float32')]),
                ]
                emit_tensor(writer, '<root>.layers.0#0#op:aten::to.dtype/0/0#0', 'op', 'op:aten::to.dtype/0/0',
                            'torch.float32', [1.0, 2.0], sid=sid_to, src=['<root>.layers.0#0#in/0#0'], cfg=cfg_up)
                # Downcast back to model dtype (fp32 vs bf16)
                cfg_down = [
                    dict(name='self', value=[dict(p='0', k='tensor', shape=[2], dtype='torch.float32', layout='torch.strided', contiguous=True)]),
                    dict(name='dtype', value=[dict(p='0', k='dtype', v=tdtype)]),
                ]
                vals_down = [1.0, 2.0078125] if dtype_name == 'bfloat16' else [1.0, 2.001]
                emit_tensor(writer, '<root>.layers.0#0#op:aten::to.dtype/1/0#0', 'op', 'op:aten::to.dtype/1/0',
                            tdtype, vals_down, sid=sid_to, src=['<root>.layers.0#0#op:aten::to.dtype/0/0#0'], cfg=cfg_down)
                # Residual add: ref aliased residual to to.dtype/0, cmp kept in/0
                cfg_add = [
                    dict(name='self', value=[dict(p='0', k='tensor', shape=[2], dtype=tdtype, layout='torch.strided', contiguous=True)]),
                    dict(name='other', value=[dict(p='0', k='tensor', shape=[2], dtype=tdtype, layout='torch.strided', contiguous=True)]),
                ]
                res_src = '<root>.layers.0#0#op:aten::to.dtype/0/0#0' if dtype_name == 'float32' else '<root>.layers.0#0#in/0#0'
                emit_tensor(writer, '<root>.layers.0#0#op:aten::add.Tensor/1/0#0', 'op', 'op:aten::add.Tensor/1/0',
                            tdtype, [2.0, 4.0078125 if dtype_name == 'bfloat16' else 4.001], sid=sid_add,
                            src=[res_src, '<root>.layers.0#0#op:aten::to.dtype/1/0#0'], cfg=cfg_add)
                emit_tensor(writer, '<root>.layers.0#0#out#0', 'out', 'out',
                            tdtype, [2.0, 4.0078125 if dtype_name == 'bfloat16' else 4.001])
            finalize(run)
            return run

        ref = make_store('ref-fp32', 'float32')
        cmp = make_store('cmp-bf16', 'bfloat16')
        out = self.root / 'oracle-out'
        summary = generate_oracle(ref, cmp, out, declare={'differences': ['dtype']})
        self.assertEqual(summary['comparison_status'], 'comparable')
        self.assertEqual(summary['panels']['oracle.op_sensitivity'], 'ok')
        doc = json.loads((out / 'result.json').read_text())
        ops = doc['results']['oracle.op_sensitivity']
        align = ops['coverage']['alignment']
        self.assertEqual(align['call_config_mismatch'], 0)
        self.assertEqual(align['misaligned_producer'], 0)
        self.assertEqual(align['expected_dtype_cast'], 1)
        self.assertEqual(align['expected_noop_cast_producer'], 1)
        rows = {r['call_key']: r for r in ops['data']}
        self.assertEqual(rows['<root>.layers.0#0#op:aten::to.dtype/1/0#0']['call_config_status'], 'expected_dtype_cast')
        self.assertEqual(rows['<root>.layers.0#0#op:aten::add.Tensor/1/0#0']['input_status'], 'different')
        self.assertIsNotNone(rows['<root>.layers.0#0#op:aten::add.Tensor/1/0#0']['error_in'])
        self.assertTrue(all(r['replay_status'] == 'replay_cross_precision' for r in rows.values()))

    def test_kunlunxin_comm_flow_hint_without_fake_link(self):
        trace = [
            dict(ph='X', cat='cuda_runtime', name='cudaLaunchKernel', pid=1, tid=99, ts=100, dur=10,
                 args=dict(correlation=7)),
            dict(ph='X', cat='kernel', name='void kl3_all_reduce<bfloat16>(void*)', pid=0, tid=3, ts=105, dur=40,
                 args=dict(device=0, stream=3, correlation=7)),
        ]
        trace_path = self.root / 'comm-trace.json'
        trace_path.write_text(json.dumps(dict(traceEvents=trace)))
        prep = pipeline.prepare(trace_path, self.root / 'comm-prep', vendor='kunlunxin',
                                analysis_input=dict(calls=[dict(marker='flagprof::comm#1', group='tp', group_seq=0,
                                                                op='allreduce', rank=0)]))
        summary = json.loads((self.root / 'comm-prep/summary.json').read_text())
        da = summary['device_analysis']
        self.assertEqual(da.get('communication_reasons', {}).get('flow_has_no_registered_marker'), 1)
        self.assertTrue(any('BKCL_INFERENCE=1' in h for h in da.get('communication_hints', [])))


if __name__ == '__main__':
    unittest.main()
