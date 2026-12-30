# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Offline tests for P800 v3 runtime profile, local diagnosis runtime check,
and non-blocked Kunlunxin device error classification."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime import cli, diagnostics, diagnosis
from runtime.evidence import read, seal, write
from vendors import get_vendor


class P800V3AndDiagnosticsTests(unittest.TestCase):
    def test_p800_v3_profile_plans_and_sets_worker_env(self):
        args = cli.parser().parse_args([
            'run', '--vendor', 'kunlunxin', '--runtime-profile', 'p800-xpytorch29-v3',
            '--execution', 'local', '--device-ids', '0', '--case', 'abs', '--oplib', 'both',
        ])
        adapter, plan = cli.resolve(args)
        self.assertEqual(plan['runtime_profile'], 'p800-xpytorch29-v3')
        self.assertEqual(adapter.lock['packages']['flag-gems'], '4.2.1rc0')
        self.assertEqual(adapter.environment(0, mode='probe', local=True).get('P800_OPERATION_PROFILE'),
                         'p800-xpytorch29-v3')
        self.assertNotIn('P800_OPERATION_PROFILE',
                         get_vendor('kunlunxin', 'p800-xpytorch29').environment(0, mode='probe', local=True))
        adapter.ensure_execution_ready()

    def test_local_execution_runtime_check_is_recorded_and_passes_offline_diagnosis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src'
            src.mkdir()
            tdir = src / '0000-abs-FP32-flaggems-d0'
            tdir.mkdir()
            task = {
                'case': 'abs', 'dtype': 'FP32', 'oplib': 'flaggems', 'device_id': 0,
                'worker_device': 0, 'vendor': 'kunlunxin', 'runtime_profile': 'p800-xpytorch29-v3',
                'seed': 2026, 'applicable': True, 'case_config': {'Melements': 1}, 'directory': tdir.name,
            }
            write(tdir / 'task.json', task)
            (tdir / 'inputs.pt').write_bytes(b'in')
            (tdir / 'reference.pt').write_bytes(b'ref')
            write(tdir / 'correctness.json', {'status': 'passed'})
            write(tdir / 'probe.json', {'status': 'passed'})
            write(src / 'summary.json', {
                'schema_version': 2, 'protocol': 'operation-v2', 'status': 'passed',
                'vendor': 'kunlunxin', 'execution': 'local', 'actual_image_id': None,
                'runtime': {'validation': 'local runtime packages recorded per worker'},
                'preflight': {'status': 'externally-managed'},
                'tasks': [{**task, 'status': 'passed', 'correctness': {'status': 'passed'},
                           'routing': {'status': 'passed'}}],
            })
            seal(src)
            out_root = root / 'diag'
            with patch.object(cli, 'snapshot'), contextlib.redirect_stdout(io.StringIO()):
                rc = cli.main(['diagnose', '--source-task', str(tdir), '--result-root', str(out_root)])
            self.assertEqual(rc, 0)
            summary = read(next(out_root.glob('diagnosis-*')) / 'summary.json')
            self.assertEqual(summary['status'], 'passed')
            self.assertEqual(summary['execution_status'], 'completed')
            runtime_check = next(c for c in summary['checks'] if c['check'] == 'runtime')
            self.assertEqual(runtime_check['status'], 'recorded')

            # Docker mode without actual_image_id must still mark runtime missing.
            checks = diagnostics.inspect_evidence(
                tdir, task, {'status': 'passed', 'correctness': {'status': 'passed'}, 'routing': {'status': 'passed'}},
                {'execution': 'docker', 'actual_image_id': None, 'runtime': {'validation': 'x'}},
                {'inputs.pt', 'reference.pt', 'correctness.json', 'probe.json'},
            )
            self.assertEqual(next(c for c in checks if c['check'] == 'runtime')['status'], 'missing')

    def test_kunlunxin_device_errors_classify_without_downgrading_failed_to_blocked(self):
        adapter = get_vendor('kunlunxin', 'p800-xpytorch29-v3')
        err1 = 'RuntimeError: probe: CUDA error: invalid device function (cudaErrorInvalidDeviceFunction)'
        err2 = 'RuntimeError: probe: CUDA error: unspecified launch failure (cudaErrorLaunchFailure)'
        self.assertIsNone(adapter.diagnose(err1))
        self.assertIsNone(adapter.diagnose(err2))
        self.assertIn('cudaErrorInvalidDeviceFunction', adapter.classify_failure(err1))
        self.assertIn('cudaErrorLaunchFailure', adapter.classify_failure(err2))
        self.assertIsNone(adapter.classify_failure('RuntimeError: unrelated failure'))


if __name__ == '__main__':
    unittest.main()
