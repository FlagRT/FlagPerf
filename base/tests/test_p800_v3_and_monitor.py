# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Offline tests for P800 team v3 profile, communication qualification defaults,
and search-type capacity monitoring policy."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
REPO = BASE.parent
for p in (str(REPO), str(BASE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from base.vendors.registry import get_provider
from base.benchmarks.day6_contract import validate_config
from executors.benchmark import BenchmarkRunRequest
from executors.common import BaseRunContext, load_host_config, runtime_lock_record
from executors.bounded_benchmark import BenchmarkWorkload
from base.vendors.kunlunxin.container_probe import profile_root
from base.vendors.kunlunxin.reuse import runtime as kunlun_runtime


def _parse_simple_yaml(path: Path) -> dict:
    try:
        import yaml
        return yaml.safe_load(path.read_text())
    except ImportError:
        out = {}
        for line in path.read_text().splitlines():
            line = line.split('#', 1)[0].strip()
            if not line or ':' not in line:
                continue
            k, v = [x.strip() for x in line.split(':', 1)]
            if v == 'true':
                out[k] = True
            elif v == 'false':
                out[k] = False
            elif v.isdigit():
                out[k] = int(v)
            else:
                out[k] = v
        return out


class P800TeamV3AndMonitorTests(unittest.TestCase):
    def test_team_v3_config_and_lock_validate_without_patching(self):
        cfg_path = BASE / 'configs/kunlunxin_p800_team_v3.yaml'
        _, cfg = load_host_config(cfg_path)
        provider = get_provider('kunlunxin')
        provider.validate_config(cfg)
        lock = runtime_lock_record(cfg['runtime_profile'], vendor='kunlunxin')
        self.assertEqual(cfg['runtime_profile'], 'xpytorch_2.9_p800_team_v3')
        self.assertEqual(lock['image_manifest']['image'], cfg['image'])
        self.assertFalse(lock['image_manifest']['validated'])
        import json
        manifest = json.loads((BASE / 'vendors/kunlunxin/xpytorch_2.9_p800_team_v3/image-manifest.json').read_text())
        stack_lock = json.loads((BASE / 'vendors/kunlunxin/xpytorch_2.9_p800_team_v3/stack.lock.yaml').read_text())
        self.assertEqual(stack_lock['packages']['flag-gems'], '4.2.1rc0')
        self.assertTrue(lock['stack_lock']['sha256'])
        kunlun_runtime.validate_manifest(manifest)
        self.assertEqual(profile_root({'runtime_profile': 'xpytorch_2.9_p800_team_v3'}).name,
                         'xpytorch_2.9_p800_team_v3')
        self.assertIn('xpytorch_2.9_p800_team_v3',
                      provider.compatible_runtime_profiles('xpytorch_2.9_p800_candidate'))

    def test_comm_defaults_are_qualification_and_smoke_preserved(self):
        for family, min_iters in (('interconnect-MPI_intraserver', 1000),
                                  ('interconnect-P2P_intraserver', 1000)):
            case_dir = BASE / 'benchmarks' / family / 'kunlunxin/P800'
            default_cfg = _parse_simple_yaml(case_dir / 'case_config.yaml')
            smoke_cfg = _parse_simple_yaml(case_dir / 'case_config.smoke.yaml')
            validate_config(default_cfg, f'{family}:P800')
            validate_config(smoke_cfg, f'{family}:P800')
            self.assertEqual(default_cfg['MODE'], 'qualification')
            self.assertGreaterEqual(default_cfg['Melements'], 64)
            self.assertGreaterEqual(default_cfg['ITERS'], min_iters)
            self.assertEqual(smoke_cfg['MODE'], 'smoke')

    def test_capacity_search_monitor_policy_uses_single_sample_and_fast_interval(self):
        provider = get_provider('kunlunxin')
        ctx = BaseRunContext(config=BASE / 'configs/kunlunxin_p800_team_v3.yaml',
                             physical_device_ids='0', dry_run=True, timeout=300)
        cap_req = BenchmarkRunRequest(context=ctx, case='main_memory-capacity:P800', case_config=None,
                                      nproc_per_node=1, master_port=29500, log_level='info',
                                      allow_privileged_root=False, allow_high_risk_case=True, monitor='on')
        with patch('executors.bounded_benchmark.request_assets',
                   return_value={'merged_config': {'MODE': 'capacity'}}):
            cap_wl = BenchmarkWorkload(cap_req, provider)
        self.assertTrue(cap_wl.is_capacity_search())
        cap_policy = cap_wl.monitor_policy(True)
        self.assertEqual(cap_policy['required_samples_per_target'], 1)
        self.assertLessEqual(cap_policy['target_interval_s'], 0.2)

        bw_req = BenchmarkRunRequest(context=ctx, case='main_memory-bandwidth:P800', case_config=None,
                                     nproc_per_node=1, master_port=29500, log_level='info',
                                     allow_privileged_root=False, allow_high_risk_case=False, monitor='on')
        with patch('executors.bounded_benchmark.request_assets',
                   return_value={'merged_config': {'MODE': 'qualification'}}):
            bw_wl = BenchmarkWorkload(bw_req, provider)
        self.assertFalse(bw_wl.is_capacity_search())
        bw_policy = bw_wl.monitor_policy(True)
        self.assertEqual(bw_policy['required_samples_per_target'], 10)
        self.assertEqual(bw_policy['target_interval_s'], 1.0)


if __name__ == '__main__':
    unittest.main()
