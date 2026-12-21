# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Packaging, version surface, and installed training-adapter contract tests."""
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

import flagprof

ROOT = Path(__file__).resolve().parents[1]


class PackagingContractTests(unittest.TestCase):
    def test_pyproject_version_matches_module_version(self):
        text = (ROOT / 'pyproject.toml').read_text(encoding='utf-8')
        match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), flagprof.__version__)

    def test_cli_version_flag_matches_package_version(self):
        env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        result = subprocess.run(
            [sys.executable, '-B', '-S', '-m', 'flagprof', '--version'],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), f'flagprof {flagprof.__version__}')

    def test_package_data_assets_and_vendor_contracts_exist(self):
        pkg = Path(flagprof.__file__).resolve().parent
        required = [
            pkg / 'vendors/validation-index.json',
            pkg / 'targets/model_registry.json',
            pkg / 'workflow/templates/quickstart.yaml',
            pkg / 'workflow/templates/tp2_launch.yaml',
            pkg / 'workflow/templates/compare_components.yaml',
            pkg / 'report/assets/report.css',
            pkg / 'report/assets/report.js',
            pkg / 'report/assets/charts.js',
            pkg / 'report/assets/monitor.js',
            pkg / 'report/assets/resource.js',
            pkg / 'report/assets/workspaces.js',
        ]
        for vendor in ('ascend', 'biren', 'cambricon', 'kunlunxin', 'nvidia', 'thead'):
            required.append(pkg / 'vendors' / vendor / 'contracts/revisions.lock.json')
        for path in required:
            with self.subTest(path=str(path.relative_to(pkg))):
                self.assertTrue(path.is_file())


class ObservationSessionTests(unittest.TestCase):
    def test_import_observation_session_does_not_import_torch(self):
        code = (
            'import sys\n'
            'from flagprof.training import ObservationSession\n'
            'assert "torch" not in sys.modules\n'
            'obs = ObservationSession()\n'
            'assert obs.enabled is False\n'
            'with obs:\n'
            '    with obs.phase("forward", step=0):\n'
            '        pass\n'
            '    sentinel = object()\n'
            '    assert obs.register_model(sentinel) is sentinel\n'
            'assert "torch" not in sys.modules\n'
        )
        env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'FLAGPROF_TRAIN_OBSERVE')}
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        result = subprocess.run(
            [sys.executable, '-B', '-S', '-c', code],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_tools_flagscale_adapter_reexports_installed_class(self):
        from flagprof.training import ObservationSession
        shim_path = ROOT / 'tools/flagscale_adapter.py'
        spec = importlib.util.spec_from_file_location('_test_flagscale_adapter', shim_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertIs(module.ObservationSession, ObservationSession)

    def test_active_session_delegates_lifecycle_and_error_state(self):
        from flagprof.training import ObservationSession
        fake_handle = object()
        fake_run = Path('/tmp/fake-run')
        started = {'handle': fake_handle, 'run': fake_run}
        phase_ctx = Mock(__enter__=Mock(return_value=None), __exit__=Mock(return_value=False))

        with patch.dict(os.environ, {'FLAGPROF_TRAIN_OBSERVE': '/tmp/fake-store'}), \
             patch('flagprof.training.__main__.observation_start', return_value=started) as start_fn, \
             patch('flagprof.training.__main__.observation_close') as close_fn, \
             patch('flagprof.training.phase', return_value=phase_ctx) as phase_fn, \
             patch('flagprof.training.register_model', side_effect=lambda m: m) as reg_fn:
            with ObservationSession() as obs:
                self.assertTrue(obs.enabled)
                self.assertIs(obs.handle, fake_handle)
                self.assertEqual(obs.run, fake_run)
                with obs.phase('forward', step=2, microstep=1):
                    pass
                model = object()
                self.assertIs(obs.register_model(model), model)
            start_fn.assert_called_once()
            phase_fn.assert_called_once_with('forward', step=2, microstep=1)
            reg_fn.assert_called_once_with(model)
            close_fn.assert_called_once_with(started, failed=False, report=False)

        with patch.dict(os.environ, {'FLAGPROF_TRAIN_OBSERVE': '/tmp/fake-store'}), \
             patch('flagprof.training.__main__.observation_start', return_value=started), \
             patch('flagprof.training.__main__.observation_close') as close_fn:
            with self.assertRaisesRegex(RuntimeError, 'boom'):
                with ObservationSession():
                    raise RuntimeError('boom')
            close_fn.assert_called_once_with(started, failed=True, report=False)


if __name__ == '__main__':
    unittest.main()
