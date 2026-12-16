"""Device-free execution metadata and public CLI regression tests."""
from contextlib import redirect_stdout, redirect_stderr
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flagprof import cli, devices, registry, vendors
from flagprof.training import engine
from flagprof.training.__main__ import parser, resolve_execution


class ExecutionRegistryTests(unittest.TestCase):
    def test_only_the_selected_runtime_is_loaded(self):
        with patch.object(devices, 'import_module') as load:
            for device in ('cpu', 'cuda:1'):
                engine.ensure_backend(device)
            load.assert_not_called()
            engine.ensure_backend('supa:1')
            load.assert_called_once_with('torch_br')
            load.reset_mock()
            engine.ensure_backend('npu:0')
            load.assert_called_once_with('torch_npu')
            load.reset_mock()
            engine.ensure_backend('mlu:0')
            load.assert_called_once_with('torch_mlu')
            for family in ('xpu', 'supa-other'):
                with self.assertRaises(ValueError):
                    engine.ensure_backend(family + ':0')
            load.assert_called_once_with('torch_mlu')

    def test_execution_defaults_and_incompatible_backends(self):
        for device, backend in (('cpu', 'gloo'), ('cuda', 'nccl'), ('npu', 'hccl'),
                                ('supa', 'cpu:gloo,supa:sccl')):
            self.assertEqual(resolve_execution(device, None, 2),
                             (device if device == 'cpu' else device + ':2', backend))
        self.assertEqual(resolve_execution('supa:3', 'sccl'), ('supa:3', 'cpu:gloo,supa:sccl'))
        self.assertEqual(resolve_execution('cuda:4', 'gloo'), ('cuda:4', 'gloo'))
        for device, backend in (('cuda', 'sccl'), ('npu', 'nccl'), ('cpu', 'hccl'),
                                ('supa', 'nccl'), ('supa', 'gloo'), ('supa:-1', None)):
            with self.subTest(device=device, backend=backend), self.assertRaises(ValueError):
                resolve_execution(device, backend)

    def test_device_extension_conflicts_are_not_resolved_by_registration_order(self):
        self.addCleanup(vendors.torch_runtimes.cache_clear)
        vendors.torch_runtimes.cache_clear()
        with patch.object(vendors, 'vendor_names', return_value=('a', 'b')), \
                patch.object(vendors, 'adapter', side_effect=[
                    SimpleNamespace(TORCH_DEVICE='custom', TORCH_EXTENSION='first'),
                    SimpleNamespace(TORCH_DEVICE='custom', TORCH_EXTENSION='second')]):
            with self.assertRaisesRegex(ValueError, 'conflicting runtime'):
                vendors.torch_runtimes()

    def test_cli_options_follow_descriptors_without_loading_hardware(self):
        descriptors = tuple(d for d in registry.BUILTINS if d['id'] not in ('biren', 'telemetry.biren'))
        with patch.object(registry, 'BUILTINS', descriptors):
            self.assertNotIn('biren', vendors.vendor_names())
            self.assertNotIn('brsmi', registry.Registry.telemetry_sources())
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as rejection:
                parser().parse_args(['--outputs', '.', '--backend', 'sccl'])
            self.assertEqual(rejection.exception.code, 2)
            for command in (['telemetry', 'check'], ['watch', 'start'], ['launch'], ['seal']):
                with self.subTest(command=command), redirect_stdout(io.StringIO()) as out, \
                        self.assertRaises(SystemExit) as help_exit:
                    cli.main(command + ['--help'])
                self.assertEqual(help_exit.exception.code, 0)
                self.assertNotIn('biren', out.getvalue())
                self.assertIn('kunlunxin', out.getvalue())

    def test_launch_validates_the_selected_vendor_after_parsing(self):
        self.assertIn('gloo', vendors.launch_backends())
        for vendor in ('nvidia', 'ascend', 'thead', 'kunlunxin'):
            with self.subTest(vendor=vendor), self.assertRaises(ValueError):
                vendors.launch_backend(vendor, 'gloo')

    def test_telemetry_requires_both_a_vendor_and_a_provider(self):
        with patch.object(registry, 'BUILTINS',
                          tuple(d for d in registry.BUILTINS if d['id'] != 'telemetry.biren')):
            self.assertIn('biren', vendors.vendor_names())
            self.assertNotIn('biren', vendors.monitored_vendors())
            self.assertNotIn('host', vendors.monitored_vendors())
