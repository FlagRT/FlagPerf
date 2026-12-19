# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Device-free Base tests for MLU590 rank planning, UUID identity and legacy dispatch."""
from argparse import Namespace
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from base.toolkits._common.cambricon.MLU590.evidence import index, validate_index
from base.vendors.cambricon import container_probe
from base.vendors.cambricon.provider import binding_records, card_node
from base.vendors.protocol import ConfigurationError
from executors.benchmark import BenchmarkExecutor, BenchmarkRunRequest
from executors.common import BaseRunContext

P2P = 'interconnect-P2P_intraserver:MLU590'
MPI = 'interconnect-MPI_intraserver:MLU590'
CONFIG = BASE / 'configs/cambricon_mlu_torch210.json'


def card(index):
    return dict(host_physical_id=index, device_minor=index, host_device_node=card_node(index),
                container_node=card_node(index), pci_bdf='0000:00:0%d.0' % index, uuid='UUID%d' % index)


class PathTests(unittest.TestCase):
    def test_index_rejects_symlink_escape_even_with_matching_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'run'
            root.mkdir()
            sample = root / 'sample'
            sample.write_text('evidence')
            index(root)
            self.assertEqual(validate_index(root), [])
            target = sample.rename(root.parent / 'external')
            sample.symlink_to(target)
            self.assertIn('sample', validate_index(root))


class BindingTests(unittest.TestCase):
    def test_reversed_request_retains_rank_order_and_uses_observed_ordinals(self):
        records = binding_records([card(5), card(3)], ['UUID3', 'UUID5'])
        self.assertEqual([(r['request_index'], r['framework_local_rank'], r['host_physical_id'],
                           r['framework_logical_id']) for r in records], [(0, 0, 5, 1), (1, 1, 3, 0)])

    def test_reversed_runtime_enumeration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'enumeration order'):
            binding_records([card(3), card(5)], ['UUID5', 'UUID3'])


class ProcessScopeTests(unittest.TestCase):
    def setUp(self):
        # CI also runs this module with -S, without PyYAML. Keep real case
        # resolution, process contracts, host profile and command planning.
        config = dict(Melements=1, WARMUP=1, ITERS=2, DTYPE='float32',
                      DIST_BACKEND='cpu:gloo,mlu:cncl', IMPLEMENTATION='native-mlu', MODE='smoke')
        reader = patch('benchmarks.case_assets.read_config', return_value=config)
        reader.start()
        self.addCleanup(reader.stop)
        self.executor = BenchmarkExecutor()

    def request(self, case, ids, ranks=None):
        context = BaseRunContext(config=CONFIG, physical_device_ids=ids, timeout=600)
        return BenchmarkRunRequest(context, case, None, ranks, 29500, 'INFO', False, False,
                                   allow_candidate_runtime=True)

    def test_p2p_accepts_only_two_selected_devices_and_two_ranks(self):
        for ranks in (None, 2):
            plan = self.executor.plan(self.request(P2P, '5,3', ranks))
            self.assertEqual(plan['selection_request']['requested_ids'], [5, 3])
            self.assertEqual(plan['nproc_per_node'], 2)
            self.assertEqual(plan['runtime_requirements']['requirements']['process_scope']['nproc_per_node'], 2)
        for ids, ranks in [('1', None), ('1', 1), ('0-2', None), ('0-2', 3), ('0-7', None),
                           ('0-7', 8), ('0-7', 2), ('1,2', 3), ('0,8', 2)]:
            with self.subTest(ids=ids, ranks=ranks), self.assertRaises(ConfigurationError):
                self.executor.plan(self.request(P2P, ids, ranks))

    def test_allreduce_preserves_explicit_and_derived_world_sizes_through_execution(self):
        with patch('executors.bounded_benchmark.preflight.execute') as launch:
            for ranks in (None, 8):
                self.executor.execute(self.request(MPI, '0-7', ranks))
                self.assertEqual(launch.call_args.kwargs['prepared'][0]['nproc_per_node'], 8)
                self.assertEqual(launch.call_args.kwargs['workload'].ranks, 8)
                summary = launch.call_args.kwargs['workload'].initial_summary(launch.call_args.kwargs['prepared'][0])
                self.assertIn('8-card native-mlu', summary['qualification']['scope'])
        for ids, ranks in [('2', None), ('1,2', 8), ('0-7', 2)]:
            with self.subTest(ids=ids, ranks=ranks), self.assertRaises(ConfigurationError):
                self.executor.plan(self.request(MPI, ids, ranks))

    def test_worker_rejects_a_mismatched_process_group_before_communication(self):
        entry = BASE / 'benchmarks/interconnect-P2P_intraserver/cambricon/MLU590/main.py'
        torch = MagicMock()
        torch.distributed.get_rank.return_value = 0
        torch.distributed.get_world_size.return_value = 3
        day6 = MagicMock()
        modules = {'torch': torch, 'torch.distributed': torch.distributed, 'drivers': MagicMock(),
                   'drivers.utils': MagicMock(), 'drivers.day6': day6, 'case_assets': MagicMock()}
        modules['case_assets'].load_case_config.return_value = {'DIST_BACKEND': 'cpu:gloo,mlu:cncl'}
        with patch.dict(sys.modules, modules), patch.object(sys, 'path', sys.path[:]), \
                patch.object(sys, 'argv', [str(entry), '--vendor=cambricon/MLU590', '--node_size=2']), \
                self.assertRaisesRegex(ConfigurationError, 'exactly two'):
            runpy.run_path(str(entry), run_name='__main__')
        day6.run_p2p.assert_not_called()
        torch.distributed.destroy_process_group.assert_called_once_with()

    def test_probe_rejects_unmatched_p2p_receivers_before_runtime_startup(self):
        context = dict(schema_version=1, kind='benchmark', vendor='cambricon', timeout=600,
                       run_id='test', allow_candidate_runtime=True, case=P2P, probe_mode='performance')
        for ranks in (1, 3, 8):
            with self.subTest(ranks=ranks), self.assertRaisesRegex(ConfigurationError, 'exactly two'):
                container_probe.validate_context(dict(context, nproc_per_node=ranks), {}, [])


class LegacyDispatchTests(unittest.TestCase):
    def test_mlu_legacy_cases_do_not_require_bounded_context(self):
        torch = MagicMock()
        with patch.object(sys, 'path', [str(BASE / 'benchmarks'), *sys.path]), \
                patch.dict(sys.modules, {'torch': torch, 'torch.distributed': torch.distributed,
                                         'torch_mlu': None, 'yaml': MagicMock()}):
            for name in list(sys.modules):
                if name == 'drivers' or name.startswith('drivers.'):
                    del sys.modules[name]
            from drivers import utils
            utils.bootstrap_vendor('cambricon/MLU')
            self.assertEqual(utils.accelerator_device('cambricon/MLU', 3), 3)
            config = Namespace(vendor='cambricon/MLU')
            case = Namespace(M=2, N=2, K=2, ITERS=1, WARMUP=1)
            for precision in ('FP32', 'FP16', 'BF16'):
                with self.subTest(precision=precision):
                    entry = BASE / 'benchmarks' / ('computation-' + precision) / 'main.py'
                    main = runpy.run_path(str(entry))['main']
                    torch.mm.reset_mock()
                    with patch('builtins.print'):
                        main(config, case, 1, 2, 1)
                    self.assertEqual(torch.mm.call_count, 2)
            self.assertNotIn('drivers.cambricon', sys.modules)
            with patch.dict(sys.modules, {'torch_mlu': MagicMock()}):
                from drivers import cambricon
                with patch.object(cambricon, 'initialize') as initialize:
                    utils.bootstrap_vendor('cambricon/MLU590')
                    initialize.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
