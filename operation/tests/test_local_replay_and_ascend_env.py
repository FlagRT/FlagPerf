# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Offline tests for Operation local-mode diagnosis replay and Ascend CANN env discovery."""

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime import cli, diagnosis
from runtime.evidence import read, seal, write
from vendors.ascend import adapter as ascend_adapter


class LocalReplayAndAscendEnvTests(unittest.TestCase):
    def _create_sealed_task(self, parent: Path, *, execution: str, image_id=None) -> Path:
        parent.mkdir(parents=True, exist_ok=True)
        task_dir = parent / '0000-abs-FP32-nativetorch-d0'
        task_dir.mkdir()
        task = {
            'case': 'abs',
            'dtype': 'FP32',
            'oplib': 'nativetorch',
            'device_id': 0,
            'worker_device': 0,
            'vendor': 'nvidia',
            'seed': 2026,
            'applicable': True,
            'case_config': {'Melements': 1},
            'directory': task_dir.name,
        }
        write(task_dir / 'task.json', task)
        (task_dir / 'inputs.pt').write_bytes(b'fake-inputs')
        (task_dir / 'reference.pt').write_bytes(b'fake-reference')
        write(task_dir / 'correctness.json', {'status': 'failed'})
        write(parent / 'summary.json', {
            'schema_version': 2,
            'protocol': 'operation-v2',
            'status': 'failed',
            'vendor': 'nvidia',
            'execution': execution,
            'actual_image_id': image_id,
            'preflight': {'status': 'externally-managed'},
            'tasks': [{**task, 'status': 'failed', 'correctness': {'status': 'failed'}}],
        })
        seal(parent)
        return task_dir

    def test_diagnose_replay_auto_selects_local_for_local_source_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = self._create_sealed_task(Path(tmp) / 'src', execution='local', image_id=None)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli.main(['diagnose', '--source-task', str(task_dir), '--replay', '--dry-run'])
            self.assertEqual(rc, 0)
            plan = json.loads(out.getvalue())
            self.assertEqual(plan['execution'], 'local')
            self.assertIsNone(plan['replay_image'])

    def test_diagnose_replay_rejects_execution_mode_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            docker_task = self._create_sealed_task(
                Path(tmp) / 'docker_src', execution='docker', image_id='sha256:abc'
            )
            args = cli.parser().parse_args([
                'diagnose', '--source-task', str(docker_task), '--replay',
                '--execution', 'local', '--dry-run',
            ])
            with self.assertRaisesRegex(ValueError, 'does not match source task execution'):
                diagnosis.run(args)

    def test_diagnose_replay_executes_locally_without_docker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = self._create_sealed_task(root / 'src', execution='local', image_id=None)
            out_root = root / 'diag_out'

            def fake_run_check(pool, work, task, phase, scope, records, close_after=True):
                self.assertEqual(pool.args.execution, 'local')
                self.assertIsNone(pool.image_id)
                self.assertEqual(task['worker_device'], 0)
                if phase == 'probe':
                    write(work / 'probe.json', {'device': 'cuda:0', 'output_devices': ['cuda:0'], 'calls': []})
                    (work / 'probe.log').write_text('OPERATION_TARGET_BEGIN\nOPERATION_TARGET_END\n')
                    write(work / 'correctness.json', {'status': 'passed'})
                row = {
                    'name': phase,
                    'status': 'passed',
                    'scope': scope,
                    'observation': 'ok',
                    'evidence': [],
                    'execution_status': 'completed',
                    'elapsed_s': 0.01,
                }
                records.append(row)
                return row

            def fake_collect(pool, work, current, item, trigger, reference_row, identity):
                self.assertEqual(identity['execution'], 'local')
                item['diagnostics'] = {'status': 'passed', 'checks': []}

            with patch.object(diagnosis.subprocess, 'check_output', side_effect=AssertionError('no docker')), \
                 patch.object(diagnosis.diagnostics, 'run_check', side_effect=fake_run_check), \
                 patch.object(diagnosis.diagnostics, 'collect', side_effect=fake_collect), \
                 patch.object(diagnosis, 'inspect_source', return_value=[]), \
                 patch.object(cli.Workers, 'close'), \
                 patch.object(cli.Lease, 'acquire'), \
                 patch.object(cli.Lease, 'release'), \
                 patch.object(cli, 'snapshot'), \
                 contextlib.redirect_stdout(io.StringIO()):
                rc = cli.main([
                    'diagnose', '--source-task', str(task_dir), '--replay',
                    '--result-root', str(out_root),
                ])

            self.assertIn(rc, (0, 2))
            diag_dir = next(out_root.glob('diagnosis-*'))
            summary = read(diag_dir / 'summary.json')
            self.assertEqual(summary['execution_status'], 'completed')
            self.assertEqual(summary['replay_execution'], 'local')
            self.assertIsNone(summary['replay_image_id'])
            self.assertEqual(summary['preflight']['status'], 'externally-managed')

    def test_ascend_local_environment_discovers_cann_when_unset(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_env = Path(tmp) / 'set_env.sh'
            fake_env.write_text('#!/bin/bash\nexport ASCEND_TOOLKIT_HOME=/opt/fake_cann\n')
            ascend_adapter._CANN_ENV_CACHE.clear()
            try:
                with patch.object(ascend_adapter, 'DEFAULT_CANN_ENV', fake_env), \
                     patch.dict(os.environ, {}, clear=False):
                    os.environ.pop('ASCEND_TOOLKIT_HOME', None)
                    env = ascend_adapter.Adapter().environment(0, mode='probe', local=True)
                    self.assertNotIn('ASCEND_RT_VISIBLE_DEVICES', env)
                    self.assertEqual(env['TORCH_DEVICE_BACKEND_AUTOLOAD'], '0')
                    self.assertEqual(env['ASCEND_TOOLKIT_HOME'], '/opt/fake_cann')

                # When ASCEND_TOOLKIT_HOME is already set, do not override it.
                with patch.object(ascend_adapter, 'DEFAULT_CANN_ENV', fake_env), \
                     patch.dict(os.environ, {'ASCEND_TOOLKIT_HOME': '/already/set'}, clear=False):
                    env2 = ascend_adapter.Adapter().environment(0, mode='probe', local=True)
                    self.assertNotIn('ASCEND_TOOLKIT_HOME', env2)
            finally:
                ascend_adapter._CANN_ENV_CACHE.clear()


if __name__ == '__main__':
    unittest.main()
