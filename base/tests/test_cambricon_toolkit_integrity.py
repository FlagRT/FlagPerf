# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Exercise runner -> host -> report, substituting only the device subprocess."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE.parent))
from executors import cambricon_toolkit as toolkit
from toolkits._common.cambricon.MLU590 import contract, evidence, evidence_runner as runner, report


def read(path):
    return json.loads(path.read_text())


def fake_measure(argv, directory, *args, **kwargs):
    spec = read(directory / "child-spec.json")
    point = spec["point"]
    samples = [1000] * spec["samples"]
    child = dict(schema_version=1, point=point, repetition=spec["repetition"], repeat_count=spec["repeat_count"],
                 samples_ns=samples, payload_bytes=point["bytes"], payload_multiplier=1, unit="GB/s",
                 value=point["bytes"]/1000, verified_samples=len(samples), data_verified=True,
                 started_monotonic_ns=10**9, finished_monotonic_ns=12*10**9,
                 identity=dict(uuid_matches=True, observed_uuids=["MLU5"],
                               bindings=contract.point_bindings(point, spec["slots"], spec["visible_slots"])))
    evidence.write_json(directory / "child-record.json", child)
    return dict(returncode=0, duration_s=11)


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "example"
        self.data = self.root / "toolkit-evidence"
        self.path = self.data / "manifest.json"
        self.case = "main_memory-bandwidth"
        self.request = SimpleNamespace(compute_monitor="off", data_movement_monitor="on")
        self.monitor = Mock(origin_monotonic_s=0, samples=[
            dict(device_id="cambricon/MLU5", started_offset_s=i, finished_offset_s=i+.5,
                 valid=True, physical_id=5, values={"temperature_chip_c": 47}) for i in range(1, 11)])
        settings = dict(toolkit.DEFAULTS, **contract.SMOKE, repeat=2, minimum_seconds=0)
        context = self.root / "control/host-context.json"
        evidence.write_json(context, dict(run_id="example", settings=settings, cases=[self.case],
                                         host={"devices": [dict(host_physical_id=5, pci_bdf="pci", uuid="MLU5")]},
                                         image_identity={}))
        with patch.object(runner, "prepare", return_value={}), patch.object(runner, "command", fake_measure):
            rc = runner.main(["--context", str(context), "--output", str(self.data)])
        self.assertEqual(rc, 2)
        self.assertNotEqual(read(self.path)["diagnosis_status"], "passed")
        self.summary = dict(kind="toolkit", suite=contract.SUITE, status="running", run_id="example",
                            postflight_status="passed", lease_released=True, container_exit_code=rc,
                            resolved_plan=dict(cases=[self.case], settings=settings, point_counts={self.case: 2},
                                               selection_request={"requested_ids": [5]}))

    def finish(self, expected):
        toolkit.finalize_evidence(self.root, self.summary, self.monitor, self.request)
        manifest = read(self.path)
        for record in (self.summary, manifest, manifest["cases"][self.case]):
            self.assertEqual(record["status"], expected, self.summary)
            self.assertEqual(record["diagnosis_status"], expected)
        self.assertEqual(read(self.data / "diagnostics/coverage.json")["status"], expected)

    def test_postflight_failure_invalidates_diagnosis(self):
        self.summary.update(postflight_status="failed", status="failed")
        self.finish("failed")
        self.assertEqual(self.summary["measurement_status"], "passed")
        self.assertTrue(all(t["diagnosis_status"] == "failed" for t in read(self.path)["cases"][self.case]["targets"]))

    def test_health_fault_at_window_boundary_overrides_ten_clean_samples(self):
        self.monitor.samples.append(dict(device_id="cambricon/MLU5", started_offset_s=.8,
                                         finished_offset_s=1.1, valid=False, health_fault=True))
        self.finish("failed")
        self.assertEqual(self.summary["monitoring_status"], "failed")

    def test_interrupted_runner_never_turns_into_partial_or_passed(self):
        manifest = read(self.path)
        del manifest["finished_at"]
        manifest["status"] = "running"
        evidence.write_json(self.path, manifest)
        self.summary["container_exit_code"] = 1
        self.finish("failed")
        self.assertEqual(read(self.data / "manifest.incomplete.json"), manifest)

    def test_exit_code_must_match_completed_runner(self):
        self.summary["container_exit_code"] = 1
        self.finish("failed")

    def test_duplicate_repetition_does_not_complete_plan(self):
        manifest = read(self.path)
        targets = manifest["cases"][self.case]["targets"]
        targets[1] = targets[0]
        evidence.write_json(self.path, manifest)
        self.finish("failed")

    def test_corrupt_sample_before_finalization(self):
        evidence.write_json(next(self.data.rglob("samples.json")), dict(samples_ns=[42]))
        self.finish("failed")

    def test_report_rebuild_permits_missing_views_but_preserves_raw_index(self):
        self.finish("passed")
        evidence.write_json(self.root / "summary.json", self.summary)
        path = self.data / "monitor/samples.jsonl"
        path.parent.mkdir()
        path.write_text(json.dumps(self.monitor.samples[0]) + "\n")
        with self.assertRaisesRegex(RuntimeError, "SHA-256"):
            report.generate_and_record(self.root)
        evidence.index(self.root)
        report.generate_and_record(self.root)
        view = self.root / "report_monitor.md"
        self.assertIn("47", view.read_text())
        view.unlink()
        report.generate_and_record(self.root)
        self.assertTrue(view.is_file())
        self.assertEqual(evidence.validate_index(self.root), [])
        index = self.root / "sha256-index.json"
        original = index.read_bytes()
        sample = next(self.data.rglob("samples.json"))
        sample.write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "samples.json"):
            report.generate_and_record(self.root)
        sample.unlink()
        cmd = [sys.executable, "-B", str(BASE / "run.py"), "report", "--result-root", str(self.root.parent),
               "--run-id", "example"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("samples.json", result.stderr)
        self.assertEqual(index.read_bytes(), original)

    def test_capacity_fields_are_not_pooled(self):
        rows = [dict(field=field, unit="MiB", value=value) for field, value in
                [("Memory Capacity", 100), ("Memory Usage/free", 80), ("Memory Usage/used", 20)]]
        text = report.metric_summary(rows)
        for row in rows:
            self.assertIn(row["field"] + " n=1", text)
            self.assertIn("中位数 %.3f" % row["value"], text)
