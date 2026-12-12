"""Biren Toolkit contracts and failure paths, independent of accelerator availability."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE.parent))
from toolkits._common.biren.BR166 import contract as c
from toolkits._common.biren.BR166 import evidence as e
from toolkits._common.biren.BR166 import evidence_runner as er

# The shared host executors import Linux-only stdlib (fcntl/grp); on a Windows
# test host those classes stay skipped while the pure-stdlib contract, runner
# and status helpers still run. Linux hosts execute the full set.
try:
    from executors.toolkit import ToolkitExecutor, ToolkitRunRequest, parse_args
    from executors.biren_toolkit import compose_status, finalize_monitor, plan, settings_for, DEFAULTS
    HOST_EXECUTORS = True
except ImportError:
    HOST_EXECUTORS = False

EXEC_SKIP = "host executors are Linux-only at import time"

CONFIG = BASE / "configs" / "biren_brn_torch280.yaml"


def make_request(**overrides):
    fields = dict(
        config=CONFIG, cases=None, legacy_probe=False, compute_monitor="on",
        data_movement_monitor="on", allow_disruptive_dmi=False, latency_sizes=None,
        hccl_min_bytes="8K", hccl_max_bytes="1G", allow_privileged_root=False,
        npu_ids=None, device_ids=None, physical_device_ids="2,6",
        result_root=None, timeout=3600, dry_run=True,
        p800_options={}, thead_options={}, biren_options={},
    )
    fields.update(overrides)
    context = SimpleNamespace(
        config=fields["config"], npu_ids=fields["npu_ids"], device_ids=fields["device_ids"],
        physical_device_ids=fields["physical_device_ids"], result_root=fields["result_root"],
        timeout=fields["timeout"], dry_run=fields["dry_run"],
        selection_request=lambda: {"requested_ids": [2, 6]},
        resolved_result_root=lambda config: Path(tempfile.mkdtemp()),
    )
    request = SimpleNamespace(
        validate=lambda *, require_selection: None,
        context=context, cases=fields["cases"], legacy_probe=fields["legacy_probe"],
        compute_monitor=fields["compute_monitor"], data_movement_monitor=fields["data_movement_monitor"],
        allow_disruptive_dmi=fields["allow_disruptive_dmi"], latency_sizes=fields["latency_sizes"],
        hccl_min_bytes=fields["hccl_min_bytes"], hccl_max_bytes=fields["hccl_max_bytes"],
        allow_privileged_root=fields["allow_privileged_root"],
        p800_options=fields["p800_options"], thead_options=fields["thead_options"],
        biren_options=fields["biren_options"],
    )
    return request


class ContractTests(unittest.TestCase):
    def test_case_catalog_and_point_counts(self):
        self.assertEqual(len(c.CASES), 8)
        self.assertNotIn("computation-FP32", c.CASES)  # vendor GEMM entry writes wrong results
        dual = sum(len(c.case_points(case, [2, 6])) for case in c.CASES)
        single = sum(len(c.case_points(case, [2])) for case in c.CASES)
        # Data-movement cases run on the first selected card only; P2P runs
        # over every ordered pair (dual: 22 per-card + 8 pairs = 30).
        self.assertEqual(dual, 30)
        self.assertEqual(single, 22)
        self.assertEqual(len(c.case_points("main_memory-bandwidth", [2])), 1)
        self.assertEqual(len(c.case_points("interconnect-h2d", [2])), 2)
        self.assertEqual(len(c.case_points("interconnect-h2d-latency", [2])), 8)
        self.assertEqual(len(c.case_points("interconnect-P2P_intraserver", [2, 6])), 6)

    def test_points_cover_both_directions_explicitly(self):
        points = c.case_points("interconnect-P2P_intraserver", [2, 6])
        pairs = [(p["source"], p["destination"], p["mode"]) for p in points]
        for variant in ("uni-write", "uni-read", "bi-write"):
            self.assertIn((2, 6, variant), pairs)
            self.assertIn((6, 2, variant), pairs)  # both directions measured, never derived
        self.assertEqual(len(set(pairs)), len(pairs))

    def test_validate_selection_bounds(self):
        with self.assertRaises(ValueError):
            c.validate_selection([])
        with self.assertRaises(ValueError):
            c.validate_selection([3, 3])
        with self.assertRaises(ValueError):
            c.validate_selection([8])
        with self.assertRaises(ValueError):
            c.validate_selection([3.0])
        c.validate_selection([0, 7])

    def test_target_name_encodes_full_identity(self):
        point = {"mode": "pinned-async", "bytes": 4096, "source": 2}
        self.assertEqual(c.target_name(point, 1), "point/pinned-async-2-4096b/rep-1")
        pair = {"mode": "uni-write", "bytes": 1, "source": 6, "destination": 2}
        self.assertEqual(c.target_name(pair, 2), "point/uni-write-6-to-2/rep-2")

    def test_sample_record_validation_gates(self):
        point = {"mode": "gemm", "dtype": "FP32", "source": 2}
        record = {"schema_version": 1, "point": point, "repetition": 1, "repeat_count": 5,
                  "samples_ns": [1.0, 2.0, 3.0], "value": 1.0,
                  "identity": {"pci_matches": True, "uuid_matches": True},
                  "started_monotonic_ns": 1, "finished_monotonic_ns": 2,
                  "correctness": {"passed": True}}
        c.validate_sample_record(record, point, 3)
        bad = dict(record)
        bad["identity"] = {"pci_matches": False, "uuid_matches": True}
        with self.assertRaises(ValueError):
            c.validate_sample_record(bad, point, 3)
        short = dict(record)
        short["samples_ns"] = [1.0]
        with self.assertRaises(ValueError):
            c.validate_sample_record(short, point, 3)
        no_verify = dict(record)
        no_verify["point"] = {"mode": "uni-write", "bytes": 1, "source": 2, "destination": 6}
        del no_verify["correctness"]
        with self.assertRaises(ValueError):
            c.validate_sample_record(no_verify, no_verify["point"], 3)

    def test_metric_units_by_family(self):
        gemm = c.metric_from_record({"samples_ns": [2000, 1000, 3000], "point": {"mode": "gemm"}},
                                    "computation-FP32", 1024)
        self.assertEqual(gemm["unit"], "TFLOPS")
        bandwidth = c.metric_from_record({"samples_ns": [10], "value": 5.0, "point": {"mode": "pageable-sync", "bytes": 1}},
                                         "interconnect-h2d", 0)
        self.assertEqual(bandwidth["unit"], "GB/s")
        scopy = c.metric_from_record({"samples_ns": [10], "value": 5.0, "point": {"mode": "d2d-scopy", "bytes": 1}},
                                     "main_memory-bandwidth", 0)
        self.assertEqual(scopy["source_kind"], "sublas-Scopy")
        latency = c.metric_from_record({"samples_ns": [10], "value": 5.0, "point": {"mode": "latency", "bytes": 65536}},
                                       "interconnect-P2P_intraserver-latency", 0)
        self.assertEqual(latency["unit"], "ns")

    def test_excluded_capabilities_carry_probe_evidence(self):
        record = c.contract_record({})
        excluded = record["excluded_capabilities"]
        self.assertIn("SUBLAS_STATUS_NOT_SUPPORTED", excluded[next(iter(excluded))])
        self.assertIn("computation-BF16", next(iter(excluded)))

    def test_latency_sizes_fixed_sweep(self):
        self.assertEqual(c.LATENCY_SIZES, (512, 4096, 65536, 1048576))
        self.assertEqual(c.P2P_LATENCY_BYTES, 65536)


class RunnerTests(unittest.TestCase):
    def test_validate_settings_ranges(self):
        base = {"payload_mib": 512, "matrix_size": 8192, "compute_samples": 50,
                "transfer_samples": 25, "latency_samples": 50, "p2p_samples": 15,
                "p2p_bytes": 40000000, "repeat": 5, "command_timeout": 600,
                "compute_timeout": 900, "warmup": 5}
        self.assertEqual(er.validate_settings(dict(base)), base)
        for key, value in (("payload_mib", 0), ("matrix_size", 16384), ("compute_samples", 1),
                           ("p2p_bytes", 3), ("repeat", 0)):
            bad = dict(base)
            bad[key] = value
            with self.assertRaises(ValueError):
                er.validate_settings(bad)

    def test_samples_for_routes_every_registered_mode(self):
        settings = {"compute_samples": 50, "transfer_samples": 25, "latency_samples": 10,
                    "p2p_samples": 15, "compute_timeout": 900, "command_timeout": 600}
        for case in c.CASES:
            for point in c.case_points(case, [2, 6]):
                samples, timeout, multiplier = er.samples_for(case, point, settings)
                self.assertGreaterEqual(samples, 1)
                self.assertGreater(timeout, 0)
                self.assertGreaterEqual(multiplier, 1)
                if point["mode"] == "d2d-scopy":
                    self.assertEqual(multiplier, 2)
                if "latency" in case and point["mode"] in ("pageable-sync", "pinned-async"):
                    self.assertEqual(samples, 10)  # latency sweeps use the latency sampler

    def test_unregistered_compute_case_stays_documented_for_post_fix(self):
        self.assertIn("computation-FP32", c.COMPUTE_CASES)
        excluded = c.contract_record({})["excluded_capabilities"]
        head = next(iter(sorted(excluded)))
        self.assertIn("computation-FP32", head)
        self.assertIn("wrong results", excluded[head])
        self.assertIn("torch.mm", excluded[head])

    def test_runner_rejects_unregistered_case(self):
        context = {"host": {"devices": []}, "settings": {}, "cases": ["computation-BF16"],
                   "runtime_lock": {}, "image_identity": {}, "run_id": "x",
                   "context_sha256": "x"}
        with tempfile.TemporaryDirectory() as tmp:
            context_path = Path(tmp) / "context.json"
            context_path.write_text(json.dumps(context))
            with self.assertRaises(ValueError):
                er.main(["--context", str(context_path), "--output", str(Path(tmp) / "out")])


@unittest.skipUnless(HOST_EXECUTORS, EXEC_SKIP)
class PlanTests(unittest.TestCase):
    def test_dry_run_plan_shape(self):
        with patch("executors.biren_toolkit.HostCommands"):
            static = plan(make_request(), CONFIG, {
                "vendor": "biren", "chip": "BR166", "expected_device_ids": [0, 1, 2, 3, 4, 5, 6, 7],
                "runtime_profile": "torch280_brn_candidate",
            })
        self.assertEqual(static["suite"], "biren-brn-toolkit")
        self.assertEqual(static["vendor"], "biren")
        self.assertEqual(static["chip"], "BR166")
        self.assertEqual(static["mode"], "static-dry-run")
        self.assertEqual(len(static["cases"]), 9)
        self.assertIn("identity_gate", static)
        self.assertTrue(static["excluded_capabilities"])

    def test_plan_requires_physical_ids_and_rejects_bad_cases(self):
        with self.assertRaises(Exception):
            plan(make_request(physical_device_ids=None), CONFIG, {})
        with self.assertRaises(Exception):
            plan(make_request(cases=["computation-BF16"]), CONFIG, {})
        with self.assertRaises(Exception):
            plan(make_request(cases=["computation-FP32", "computation-FP32"]), CONFIG, {})
        with self.assertRaises(Exception):
            plan(make_request(p800_options={"samples": 30}), CONFIG, {})

    def test_plan_rejects_out_of_inventory_selection(self):
        request = make_request()
        request.context.selection_request = lambda: {"requested_ids": [3]}  # the bad card
        with self.assertRaises(Exception):
            plan(request, CONFIG, {"expected_device_ids": [0, 1, 2, 4, 5, 6, 7]})

    def test_dry_run_plan_shape(self):
        with patch("executors.biren_toolkit.HostCommands"):
            static = plan(make_request(cases=["interconnect-h2d"]), CONFIG, {
                "vendor": "biren", "chip": "BR166", "expected_device_ids": [0, 1, 2, 3, 4, 5, 6, 7],
                "runtime_profile": "torch280_brn_candidate",
            })
        self.assertEqual(static["cases"], ["interconnect-h2d"])
        self.assertNotIn("computation-FP32", static["cases"])
        self.assertTrue(static["excluded_capabilities"])

    def test_settings_smoke_override(self):
        options = settings_for(make_request(biren_options={"smoke": True}))
        self.assertEqual(options["matrix_size"], 256)
        self.assertEqual(options["payload_mib"], 64)
        self.assertEqual(options["minimum_seconds"], 0.0)

    def test_defaults_use_shared_flag_registrations(self):
        self.assertEqual(DEFAULTS["repeat"], 5)
        self.assertEqual(DEFAULTS["matrix_size"], 8192)
        self.assertEqual(DEFAULTS["p2p_bytes"], 40000000)


@unittest.skipUnless(HOST_EXECUTORS, EXEC_SKIP)
class FacadeTests(unittest.TestCase):
    def test_cli_registers_biren_flag_and_parses(self):
        args = parse_args(["--config", str(CONFIG), "--physical-device-ids", "2",
                           "--latency-samples", "9", "--case", "computation-FP32"])
        self.assertEqual(args.latency_samples, 9)
        self.assertEqual(args.cases, ["computation-FP32"])
        self.assertEqual(args.physical_device_ids, "2")

    def test_request_carries_biren_options(self):
        args = parse_args(["--config", str(CONFIG), "--physical-device-ids", "2",
                           "--latency-samples", "7"])
        request = ToolkitRunRequest.from_namespace(args)
        self.assertEqual(request.biren_options["latency_samples"], 7)
        namespace = request.to_namespace()
        self.assertEqual(namespace.latency_samples, 7)
        self.assertIn("p2p_bytes", namespace.__dict__)

    def test_facade_dispatches_biren_vendor(self):
        executor = ToolkitExecutor(require_selection=False)
        request = make_request(dry_run=False)  # dry_run returns before vendor dispatch
        with patch("executors.biren_toolkit.plan", return_value={"vendor": "biren"}) as planned:
            with patch("executors.biren_toolkit.execute", return_value=0) as executed:
                self.assertEqual(executor.plan(request), {"vendor": "biren"})
                self.assertEqual(executor.execute(request), 0)
        self.assertTrue(planned.called)
        self.assertTrue(executed.called)

    def test_report_dispatch_known_suites(self):
        from generate_toolkit_report import generate_and_record
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "summary.json").write_text(json.dumps({"suite": "biren-brn-toolkit", "run_id": "r"}))
            with self.assertRaises(Exception):
                # manifest missing -> the biren generator must reject, not misrender
                generate_and_record(root)


@unittest.skipUnless(HOST_EXECUTORS, EXEC_SKIP)
class StatusTests(unittest.TestCase):
    def test_compose_status_matrix(self):
        self.assertEqual(compose_status("failed", "passed", "passed"), "failed")
        self.assertEqual(compose_status("passed", "passed", "passed"), "passed")
        self.assertEqual(compose_status("passed", "partial", "passed"), "partial")
        self.assertEqual(compose_status("passed", "passed", "not-run"), "partial")

    def test_finalize_monitor_marks_capacity_and_requires_samples(self):
        binding = {"host_physical_id": 2, "uuid": "U2"}
        target = {"target": "point/gemm-2/rep-1", "measurement_status": "passed",
                  "diagnosis_status": "passed", "bindings": [binding],
                  "measurement_window": {"started_monotonic_s": 100.0, "finished_monotonic_s": 110.0,
                                         "role": "measurement"}}
        manifest = {"cases": {"computation-FP32": {"targets": [target], "measurement_status": "passed",
                                                   "diagnosis_status": "passed"}}}
        monitor = Mock()
        monitor.origin_monotonic_s = 0.0
        monitor.samples = []
        monitor.finish = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "toolkit-evidence").mkdir()
            request = make_request()
            finalize_monitor(root, manifest, monitor, request)
        self.assertEqual(target["monitoring_status"], "partial")  # zero valid samples in window
        capacity = {"target": "point/capacity-query-2/rep-1", "measurement_status": "passed",
                    "diagnosis_status": "passed", "bindings": [binding],
                    "measurement_window": {"started_monotonic_s": 100.0, "finished_monotonic_s": 100.5,
                                           "role": "capacity-query"}}
        manifest2 = {"cases": {"main_memory-capacity": {"targets": [capacity], "measurement_status": "passed",
                                                        "diagnosis_status": "passed"}}}
        monitor = Mock()
        monitor.origin_monotonic_s = 0.0
        monitor.samples = []
        monitor.finish = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            finalize_monitor(Path(tmp), manifest2, monitor, make_request())
        # capacity is a static query: its own raw query is the observation
        self.assertEqual(capacity["monitoring_status"], "passed")
        self.assertEqual(capacity["status"], "passed")
        # without a monitor the layer stays honestly not-run and the case partial
        capacity2 = dict(capacity, monitoring_status="not-run", status="partial")
        self.assertEqual(compose_status("passed", "not-run", "passed"), "partial")


@unittest.skipUnless(sys.platform != 'win32', 'POSIX subprocess semantics')
class EvidenceTests(unittest.TestCase):
    def test_command_refuses_overwrite_and_records_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = e.command([sys.executable, "-c", "print('x')"], root / "d", root, stem="m")
            self.assertEqual(record["returncode"], 0)
            self.assertLess(record["started_monotonic_s"], record["finished_monotonic_s"])
            with self.assertRaises(FileExistsError):
                e.command([sys.executable, "-c", "print('x')"], root / "d", root, stem="m")

    def test_index_is_complete_and_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_text("a")
            e.index(root)
            self.assertEqual(e.validate_index(root), [])
            (root / "b.txt").write_text("b")
            self.assertIn("unindexed:b.txt", e.validate_index(root))


if __name__ == "__main__":
    unittest.main()
