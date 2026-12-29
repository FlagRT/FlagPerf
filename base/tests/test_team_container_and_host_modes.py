# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Offline tests for Base Benchmark container/local modes and Ascend Toolkit host mode."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import run as base_run
from executors import benchmark, toolkit
from executors.common import ConfigurationError


class BenchmarkTeamModesTests(unittest.TestCase):
    def test_container_mode_validation_and_dry_run(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = base_run.main([
                "benchmark", "run", "--execution", "container",
                "--case", "computation-FP16", "--device-ids", "4", "--dry-run",
            ])
        self.assertEqual(code, 2)
        self.assertIn("--container", stderr.getvalue())

        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = base_run.main([
                "benchmark", "run",
                "--execution", "container", "--container", "team-train-v4",
                "--case", "interconnect-MPI_intraserver",
                "--device-ids", "4,6", "--dry-run",
            ])
        self.assertEqual(code, 0)
        plan = json.loads(stdout.getvalue())
        self.assertEqual(plan["execution"], "container")
        self.assertEqual(plan["container"], "team-train-v4")
        self.assertFalse(plan["permissions"]["privileged_root"])
        self.assertTrue(plan["monitoring"]["enabled"])

    def test_local_mode_validation_and_dry_run(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = base_run.main([
                "benchmark", "run", "--execution", "local",
                "--case", "computation-FP16", "--npu-ids", "2", "--dry-run",
            ])
        self.assertEqual(code, 2)
        self.assertIn("--device-ids", stderr.getvalue())

        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = base_run.main([
                "benchmark", "run", "--execution", "local",
                "--case", "interconnect-MPI_intraserver",
                "--device-ids", "0,1", "--dry-run",
            ])
        self.assertEqual(code, 0)
        plan = json.loads(stdout.getvalue())
        self.assertEqual(plan["execution"], "local")
        self.assertEqual(plan["image"], "local-python-environment")
        self.assertFalse(plan["permissions"]["privileged_root"])
        self.assertFalse(plan["monitoring"]["enabled"])

    def test_container_device_mapping_and_bind_mount_resolution(self) -> None:
        info = {
            "HostConfig": {
                "Privileged": False,
                "Devices": [
                    {"PathOnHost": "/dev/davinci6", "PathInContainer": "/dev/davinci6"},
                    {"PathOnHost": "/dev/davinci4", "PathInContainer": "/dev/davinci4"},
                    {"PathOnHost": "/dev/davinci_manager", "PathInContainer": "/dev/davinci_manager"},
                ],
            }
        }
        mapped = benchmark._container_mapped_ascend_dies(info)
        self.assertEqual(mapped, [4, 6])
        self.assertEqual(
            benchmark._resolve_container_visible_devices([4], mapped, privileged=False),
            "0",
        )
        self.assertEqual(
            benchmark._resolve_container_visible_devices([6], mapped, privileged=False),
            "1",
        )
        self.assertEqual(
            benchmark._resolve_container_visible_devices([4, 6], mapped, privileged=False),
            "0,1",
        )
        with self.assertRaisesRegex(ConfigurationError, "not mapped"):
            benchmark._resolve_container_visible_devices([2], mapped, privileged=False)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sub = root / "runs" / "case1"
            sub.mkdir(parents=True)
            mounts = [
                {"Type": "bind", "Source": str(root), "Destination": "/workspace/ro", "RW": False},
                {"Type": "bind", "Source": str(root / "runs"), "Destination": "/workspace/runs", "RW": True},
            ]
            self.assertEqual(
                benchmark._container_bind_path(sub, mounts, require_rw=True),
                "/workspace/runs/case1",
            )
            self.assertIsNone(
                benchmark._container_bind_path(root / "other", mounts, require_rw=True)
            )
            self.assertEqual(
                benchmark._container_bind_path(root / "other", mounts, require_rw=False),
                "/workspace/ro/other",
            )

    def test_local_mode_execute_passes_and_writes_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result_root = Path(tmp) / "results"
            captured: dict[str, object] = {}

            def fake_run(cmd, **kwargs):
                captured["cmd"] = cmd
                captured["env"] = kwargs.get("env")
                run_dir = next(result_root.glob("benchmark-*"))
                log_path = run_dir / "computation-FP16" / "127.0.0.1_noderank0" / "benchmark.log.txt"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text(
                    "[FlagPerf Result]Rank 0's computation-FP16=240.5TFLOPS\n",
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(cmd, 0, "ok\n", "")

            with mock.patch.object(benchmark.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(benchmark, "DeviceLease") as lease_cls, \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                lease_cls.return_value.record.return_value = {"devices": [0]}
                code = base_run.main([
                    "benchmark", "run", "--execution", "local",
                    "--case", "computation-FP16", "--device-ids", "0",
                    "--cann-env", str(Path(tmp) / "missing_set_env.sh"),
                    "--result-root", str(result_root),
                ])

            self.assertEqual(code, 0)
            env = captured["env"]
            assert isinstance(env, dict)
            self.assertEqual(env["TORCH_DEVICE_BACKEND_AUTOLOAD"], "0")
            self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], "0")
            self.assertEqual(env["GEMS_VENDOR"], "ascend")
            run_dir = next(result_root.glob("benchmark-*"))
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "passed")
            self.assertEqual(summary["execution"], "local")
            self.assertEqual(summary["runtime"]["execution_mode"], "local")
            self.assertTrue((run_dir / "report.md").is_file())

    def test_container_mode_execute_uses_docker_exec_and_never_rm_on_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            result_root = root / "results"
            result_root.mkdir()
            container_info = {
                "Name": "/flagrt-train-v4-env-v0-910c",
                "Image": "sha256:9d3b597d",
                "State": {"Running": True},
                "Config": {"Image": "flagrt/ascend-operator-runtime-comm:v4", "Labels": {}},
                "HostConfig": {
                    "Privileged": False,
                    "Devices": [
                        {"PathOnHost": "/dev/davinci4", "PathInContainer": "/dev/davinci4"},
                        {"PathOnHost": "/dev/davinci6", "PathInContainer": "/dev/davinci6"},
                    ],
                },
                "Mounts": [
                    {"Type": "bind", "Source": str(result_root), "Destination": "/workspace/runs", "RW": True},
                ],
            }

            def fake_preflight(rdir, config, ctx, *, label="host-preflight"):
                pf = rdir / f"{label}.json"
                pf.write_text(json.dumps({
                    "selection": {
                        "source": "device-ids",
                        "requested_ids": [4, 6],
                        "selected_device_ids": [4, 6],
                    },
                    "actual_device_map": [
                        {"npu_id": 2, "chip_id": 0, "logic_id": 4},
                        {"npu_id": 3, "chip_id": 0, "logic_id": 6},
                    ],
                }), encoding="utf-8")
                return pf

            seen_cmds: list[list[str]] = []

            def fake_subproc(cmd, **kwargs):
                seen_cmds.append(list(cmd))
                run_dir = next(result_root.glob("benchmark-*"))
                log_path = run_dir / "interconnect-MPI_intraserver" / "127.0.0.1_noderank0" / "benchmark.log.txt"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text(
                    "[FlagPerf Result]Rank 0's interconnect-MPI_intraserver=42.1GB/s\n"
                    "[FlagPerf Result]Rank 1's interconnect-MPI_intraserver=42.2GB/s\n",
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(cmd, 0, "done\n", "")

            with mock.patch.object(benchmark, "docker_inspect_container", return_value=container_info), \
                 mock.patch.object(benchmark, "run_host_preflight", side_effect=fake_preflight), \
                 mock.patch.object(benchmark, "_stage_base_into_container", return_value=("/tmp/fp-base", "/tmp/fp-base/base")), \
                 mock.patch.object(benchmark, "_cleanup_container_staging") as cleanup_mock, \
                 mock.patch.object(benchmark, "DeviceLease") as lease_cls, \
                 mock.patch.object(Path, "exists", return_value=True), \
                 mock.patch.object(benchmark.subprocess, "run", side_effect=fake_subproc), \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                lease_cls.return_value.record.return_value = {"devices": [4, 6]}
                code = base_run.main([
                    "benchmark", "run",
                    "--execution", "container", "--container", "flagrt-train-v4-env-v0-910c",
                    "--case", "interconnect-MPI_intraserver",
                    "--device-ids", "4,6", "--monitor", "off",
                    "--result-root", str(result_root),
                ])

            self.assertEqual(code, 0)
            self.assertEqual(len(seen_cmds), 1)
            exec_cmd = seen_cmds[0]
            self.assertEqual(exec_cmd[:2], ["docker", "exec"])
            self.assertIn("ASCEND_RT_VISIBLE_DEVICES=0,1", exec_cmd)
            self.assertIn("FLAGCX_TORCH_BACKEND=flagos", exec_cmd)
            self.assertIn("TORCH_DEVICE_BACKEND_AUTOLOAD=0", exec_cmd)
            cleanup_mock.assert_called_once()
            run_dir = next(result_root.glob("benchmark-*"))
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "passed")
            self.assertEqual(summary["runtime"]["container_name"], "flagrt-train-v4-env-v0-910c")
            self.assertTrue((run_dir / "report.md").is_file())


class ToolkitHostModeTests(unittest.TestCase):
    def test_host_mode_dry_run_requires_no_privileged_root(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = base_run.main([
                "toolkit", "run", "--execution", "host",
                "--case", "computation-FP16", "--device-ids", "4",
                "--allow-disruptive-dmi", "--dry-run",
            ])
        self.assertEqual(code, 0)
        plan = json.loads(stdout.getvalue())
        self.assertEqual(plan["execution"], "host")
        self.assertEqual(plan["image"], "host-direct")
        self.assertFalse(plan["permissions"]["privileged_root"])
        self.assertTrue(plan["permissions"]["active_dmi"])

    def test_toolbox_auto_discovery_skips_old_version_and_picks_26_1_0(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_tb = root / "old_tb"
            (old_tb / "latest").mkdir(parents=True)
            (old_tb / "latest" / "ascend_toolbox_install.info").write_text("version=7.2.RC1\n")

            good_tb = root / "good_tb"
            (good_tb / "latest").mkdir(parents=True)
            (good_tb / "latest" / "ascend_toolbox_install.info").write_text("version=26.1.0\n")

            with mock.patch.dict(os.environ, {"FLAGPERF_TOOLBOX_DIR": str(good_tb)}, clear=False):
                path, ver, _ = toolkit.resolve_toolbox_installation(
                    None, str(old_tb), auto_discover=True
                )
            self.assertEqual(path, good_tb.resolve())
            self.assertEqual(ver, "26.1.0")

            # Explicit --toolbox-path does NOT silently fall back.
            with mock.patch.dict(os.environ, {"FLAGPERF_TOOLBOX_DIR": str(good_tb)}, clear=False):
                with self.assertRaisesRegex(RuntimeError, "7.2.RC1"):
                    toolkit.resolve_toolbox_installation(
                        old_tb, str(good_tb), auto_discover=True
                    )

    def test_host_mode_execute_runs_evidence_runner_without_docker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tb = root / "toolbox"
            (tb / "latest").mkdir(parents=True)
            (tb / "latest" / "ascend_toolbox_install.info").write_text("version=26.1.0\n")
            (tb / "set_env.sh").write_text("# dummy\n")
            cann = root / "cann"
            cann.mkdir()
            (cann / "set_env.sh").write_text("# dummy\n")

            config = {
                "schema_version": 1,
                "vendor": "ascend",
                "image": "legacy-unused",
                "shm_size": "8g",
                "expected_device_ids": [0, 1],
                "result_root": str(root / "results"),
                "required_devices": [],
                "host_mounts": [],
                "requires_privileged_root": True,
                "toolbox_host_path": "/nonexistent",
            }
            args = toolkit.parse_args([
                "--execution", "host",
                "--toolbox-path", str(tb),
                "--cann-path", str(cann),
                "--mpich-path", str(root / "no-mpich"),
                "--allow-disruptive-dmi",
                "--device-ids", "0",
                "--case", "computation-FP16",
                "--result-root", str(root / "results"),
            ])

            def fake_preflight(rdir, expected, *, npu_ids=None, device_ids=None):
                pf = rdir / "preflight.json"
                pf.write_text(json.dumps({
                    "selection": {
                        "source": "device-ids",
                        "requested_ids": [0],
                        "selected_device_ids": [0],
                    },
                    "actual_device_map": [{"npu_id": 0, "chip_id": 0, "logic_id": 0}],
                }), encoding="utf-8")
                return pf

            seen_cmd: list[str] = []

            def fake_run(cmd, **kwargs):
                seen_cmd.extend(cmd)
                run_dir = next((root / "results").iterdir())
                ev = run_dir / "toolkit-evidence"
                ev.mkdir(parents=True, exist_ok=True)
                (ev / "manifest.json").write_text(
                    json.dumps({"schema_version": 3, "status": "passed"}),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(cmd, 0, "ok\n", "")

            with mock.patch.object(toolkit, "load_host_config", return_value=(root / "cfg.yaml", config)), \
                 mock.patch.object(toolkit, "docker_inspect", side_effect=AssertionError("no docker")), \
                 mock.patch.object(toolkit, "validate_runtime_identity", side_effect=AssertionError("no lock")), \
                 mock.patch.object(toolkit, "run_host_preflight", side_effect=fake_preflight), \
                 mock.patch.object(toolkit, "DeviceLease") as lease_cls, \
                 mock.patch.object(toolkit, "generate_report_safely") as report_mock, \
                 mock.patch.object(Path, "glob", return_value=[Path("/dev/davinci0")]), \
                 mock.patch.object(Path, "exists", return_value=True), \
                 mock.patch.object(toolkit.subprocess, "run", side_effect=fake_run), \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                lease_cls.return_value.record.return_value = {"devices": [0]}
                code = toolkit.execute_toolkit(args)

            self.assertEqual(code, 0)
            self.assertEqual(seen_cmd[:2], ["bash", "-c"])
            self.assertIn("FLAGPERF_EXECUTION_CONTEXT=host", seen_cmd[2])
            self.assertIn("evidence_runner.py", seen_cmd[2])
            self.assertIn(str(tb / "set_env.sh"), seen_cmd[2])
            report_mock.assert_called_once()
            run_dir = next((root / "results").iterdir())
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "passed")
            self.assertEqual(summary["execution_context"], "host")
            self.assertFalse(summary["privileged_root"])
            self.assertEqual(summary["toolbox_version"], "26.1.0")


if __name__ == "__main__":
    unittest.main()
