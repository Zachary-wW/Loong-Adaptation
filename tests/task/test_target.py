"""CPU-only tests for the formal GPU TARGET Task path.

The collector, bubblewrap executable and nvidia-smi are deterministic stubs.
No real GPU is required or exercised by this module.
"""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import yaml

from task import TaskError
from task.gpu_sandbox import AUXILIARY_DEVICES, GpuSandbox
from task.preflight import fingerprint, sha256_file
from task.target import ARTIFACTS, CHECKS, RECORD_VERSION, load_binding
from tests.target_fixture import EXPECTED, TargetFixture, existing_test_gpu_mounts, portable_target_command


def tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_dir():
            digest.update(b"D\0" + relative.encode() + b"\0")
        else:
            digest.update(b"F\0" + relative.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def setenv_value(argv: list[str], name: str) -> str:
    for index, token in enumerate(argv):
        if token == "--setenv" and argv[index + 1] == name:
            return argv[index + 2]
    raise AssertionError(f"missing --setenv {name}")


class TargetBindingTests(TargetFixture):
    def setUp(self):
        super().setUp()
        self.prepare_freeze()
        self.candidate = self.make_candidate()
        self.collector = self.make_collector()
        self.bwrap = self.make_bwrap()
        self.binding = self.write_binding(self.collector, self.bwrap)
        self.contract = yaml.safe_load((self.frozen / "task.yaml").read_text())

    def load(self):
        return load_binding(self.binding, frozen=self.frozen, contract=self.contract)

    def change(self, mutate):
        document = json.loads(self.binding.read_text())
        mutate(document)
        self.binding.write_text(json.dumps(document))

    def test_binding_accepts_the_full_device_allocation(self):
        binding = self.load()
        self.assertEqual(binding.candidate_fingerprint, fingerprint(self.candidate))
        self.assertEqual(binding.candidate_id, "c-" + binding.candidate_fingerprint)
        self.assertEqual(binding.gpu_indices, ("0", "1"))
        self.assertEqual(binding.gpu_uuids, ("GPU-fixture-zero", "GPU-fixture-one"))
        self.assertEqual(binding.repetitions, {"functional": 1, "data": 1, "numerics": 1})
        self.assertEqual(binding.expected, EXPECTED)
        self.assertEqual(binding.sandbox.executable, self.bwrap.resolve())

    def test_binding_rejects_device_count_mismatch(self):
        def mutate(document):
            document["gpu"]["visible_devices"] = ["0"]
            document["gpu"]["selected_uuids"] = ["GPU-fixture-zero"]

        self.change(mutate)
        with self.assertRaisesRegex(TaskError, "must match budget.gpus"):
            self.load()

    def test_binding_rejects_duplicate_devices(self):
        def mutate(document):
            document["gpu"]["visible_devices"] = ["0", "0"]

        self.change(mutate)
        with self.assertRaisesRegex(TaskError, "contains duplicates"):
            self.load()

    def test_binding_rejects_changed_collector(self):
        self.collector.write_text(self.collector.read_text() + "\n# changed\n")
        with self.assertRaisesRegex(TaskError, "collector digest"):
            self.load()

    def test_direct_binding_checks_placement_before_launch(self):
        from task.placement import baseline
        plan = {"model_key": "fixture", "paths": {"model": "model", "data": "data"}}
        self.contract.update(placement=plan, landing_dir="model", write_paths=list(plan["paths"]),
                             placement_baseline=baseline(self.candidate, plan))
        for role in ("model", "data"):
            (self.candidate / role).mkdir()
            (self.candidate / role / "net.py").write_text("class Model: pass")
        self.binding = self.write_binding(self.collector, self.bwrap)
        with self.assertRaisesRegex(TaskError, "expected model package"):
            self.load()

    def test_binding_rejects_changed_candidate(self):
        (self.candidate / "recipe.json").write_text('{"registry":"changed"}')
        with self.assertRaisesRegex(TaskError, "candidate fingerprint"):
            self.load()

    def test_cpu_test_environment_cannot_replace_gpu_sandbox(self):
        override = self.root / "override-bwrap"
        override.write_text("#!/bin/dash\nexit 0\n")
        override.chmod(0o755)
        with patch.dict(os.environ, {"MODELADAPTER_TEST_BWRAP": str(override)}):
            binding = self.load()
        self.assertEqual(binding.sandbox.executable, self.bwrap)
        self.assertEqual(binding.sandbox.digest, sha256_file(self.bwrap))

    def test_unknown_or_unpinned_sandbox_cannot_run(self):
        for protocol in ("none", "", None, "launcher-v2"):
            self.change(lambda doc: doc["sandbox"].update(protocol=protocol))
            with self.assertRaisesRegex(TaskError, "unsupported GPU sandbox protocol"):
                self.load()
        self.change(lambda doc: doc["sandbox"].update(protocol="launcher-v1", sha256="0" * 64))
        with self.assertRaisesRegex(TaskError, "executable changed"):
            self.load()

    def test_operator_launcher_cannot_come_from_the_candidate(self):
        exe = self.candidate / "launcher"
        self.write_exec(exe, "#!/bin/sh\nexit 1\n")
        self.change(lambda doc: doc["candidate"].update(sha256=fingerprint(self.candidate)))
        self.change(lambda doc: doc["sandbox"].update(protocol="launcher-v1", path=str(exe),
                                                      sha256=sha256_file(exe)))
        with self.assertRaisesRegex(TaskError, "outside the candidate"):
            self.load()

    def test_sandbox_command_mounts_only_the_selected_gpu_and_no_network(self):
        devices = self.root / "fake-dev"
        devices.mkdir()
        (devices / "nvidia0").write_text("")
        (devices / "nvidia1").write_text("")
        for name in AUXILIARY_DEVICES:
            (devices / name).write_text("")
        output = self.root / "output"
        output.mkdir()
        with patch("task.gpu_sandbox.DEVICE_ROOT", devices), existing_test_gpu_mounts():
            sandbox = GpuSandbox.bind({"path": str(self.bwrap), "sha256": sha256_file(self.bwrap)})
            argv = sandbox.command(
                sys.executable, self.collector, self.candidate, self.frozen / "task.yaml",
                output, [self.config], ["--check-id", "functional", "--attempt-id", "t-fixture",
                                        "--repetition", "1"], ["0", "1"])

        self.assertEqual(argv.count("--dev-bind"), 2)
        self.assertIn(str(devices / "nvidia0"), argv)
        self.assertIn(str(devices / "nvidia1"), argv)
        self.assertEqual(argv.count("--dev-bind-try"), len(AUXILIARY_DEVICES))
        self.assertIn("--unshare-net", argv)
        self.assertEqual(setenv_value(argv, "CUDA_VISIBLE_DEVICES"), "0,1")
        self.assertEqual(setenv_value(argv, "USER"), "root")
        self.assertEqual(setenv_value(argv, "LOGNAME"), "root")
        self.assertIn("--ro-bind", argv)
        self.assertIn("--bind", argv)
        self.assertIn("--clearenv", argv)
        self.assertIn("/etc/passwd", argv)
        self.assertIn("/etc/group", argv)
        self.assertIn("--proc", argv)
        self.assertEqual(argv[argv.index("--proc") + 1], "/proc")
        self.assertIn("--symlink", argv)
        self.assertEqual(argv[argv.index("--chdir") + 1], "/output")
        self.assertEqual(argv[argv.index("--bind") + 1], str(output))
        self.assertEqual(setenv_value(argv, "PATH"),
                         "/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
        self.assertIn("/inputs/collector.py", argv)
        self.assertIn("/inputs/snapshot", argv)
        self.assertIn("/inputs/task.yaml", argv)
        self.assertNotIn(str(self.candidate), argv[argv.index("--") + 1:])

    def test_sandbox_binds_a_symlinked_virtualenv_python(self):
        devices = self.root / "fake-dev"
        devices.mkdir()
        (devices / "nvidia0").write_text("")
        (devices / "nvidia1").write_text("")
        for name in AUXILIARY_DEVICES:
            (devices / name).write_text("")
        output = self.root / "venv-output"
        output.mkdir()
        venv = self.root / "venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
        python = venv / "bin" / "python"
        python.symlink_to(sys.executable)
        with patch("task.gpu_sandbox.DEVICE_ROOT", devices), existing_test_gpu_mounts():
            sandbox = GpuSandbox.bind({"path": str(self.bwrap), "sha256": sha256_file(self.bwrap)})
            argv = sandbox.command(
                str(python), self.collector, self.candidate, self.frozen / "task.yaml",
                output, [], ["--check-id", "functional"], ["0", "1"])

        ro_bind_pairs = {
            (argv[index + 1], argv[index + 2])
            for index, token in enumerate(argv[:-2])
            if token == "--ro-bind"
        }
        self.assertIn((str(venv), str(venv)), ro_bind_pairs)


class TargetPublicationTests(TargetFixture):
    def test_terminating_task_reaps_the_launcher_group(self):
        self.prepare_freeze()
        self.make_candidate()
        marker = self.root / "launcher.pid"
        launcher = self.sandbox_stub("operator")
        self.write_exec(launcher, f'#!/bin/sh\necho $$ > "{marker}"\nexec /bin/sleep 15\n')
        sandbox = dict(path=str(launcher), sha256=sha256_file(launcher), protocol="launcher-v1")
        self.write_binding(self.make_collector(), launcher, sandbox=sandbox)
        output = self.root / "target-evidence"
        cmd = portable_target_command(
            ["target", "--frozen", str(self.frozen), "--binding", str(self.binding),
             "--output", str(output)], self.root / "portable-devices")
        with subprocess.Popen(cmd, cwd=self.root, env=self.target_env, stderr=subprocess.PIPE) as task:
            try:
                deadline = time.monotonic() + 10
                while not marker.exists() and task.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(marker.exists())
                task.terminate()
                _, error = task.communicate(timeout=5)
                self.assertEqual(task.returncode, 2, error)
                with self.assertRaises(ProcessLookupError):
                    os.killpg(int(marker.read_text()), 0)
                self.assertFalse(output.exists())
            finally:
                if task.poll() is None:
                    task.kill()

    def test_failed_operator_launcher_does_not_run_collector_or_publish(self):
        self.prepare_freeze()
        self.make_candidate()
        marker = self.root / "must-not-run"
        launcher = self.sandbox_stub("operator")
        self.write_exec(launcher, "#!/bin/sh\nexit 19\n")
        sandbox = dict(path=str(launcher), sha256=sha256_file(launcher), protocol="launcher-v1")
        self.write_binding(self.make_collector(marker), launcher, sandbox=sandbox)
        result = self.run_target(expected=2)
        self.assertIn("collector exited 19", result.stderr)
        self.assertFalse(marker.exists())
        self.assertFalse((self.root / "target-evidence").exists())

    def test_target_publishes_protected_record_and_runs_each_check_once(self):
        marker = self.root / "collector-ran"
        target = self.prepare_target(marker)
        result = json.loads(self.result.stdout)
        record = json.loads((target / "target-record.json").read_text())

        self.assertEqual(result["status"], "TARGET_READY")
        self.assertEqual(result["evidence_kind"], "official_target")
        self.assertFalse(result["formal_acceptance"])
        self.assertEqual(record["schema_version"], RECORD_VERSION)
        self.assertEqual(record["task_id"], self.task["task_id"])
        self.assertEqual(record["candidate_fingerprint"], fingerprint(self.candidate))
        self.assertEqual(record["candidate_id"], "c-" + fingerprint(self.candidate))
        self.assertEqual(record["gpu"]["visible_devices"], ["0", "1"])
        self.assertEqual(record["gpu"]["selected_uuids"],
                         ["GPU-fixture-zero", "GPU-fixture-one"])
        self.assertEqual(record["gpu"]["min_free_memory_mib"], 4096)
        self.assertEqual(set(record["invocations"]), set(CHECKS))
        self.assertEqual(set(record["artifacts"]),
                         {f"{check}/run-001/{name}"
                          for check in CHECKS for name in ARTIFACTS[check]})
        for check in CHECKS:
            self.assertEqual(set(record["invocations"][check]), {"run-001"})
        for relative, identity in record["artifacts"].items():
            data = (target / relative).read_bytes()
            self.assertEqual(identity, {"sha256": hashlib.sha256(data).hexdigest(),
                                        "size": len(data)})
        self.assertEqual(sha256_file(target / "target-record.json"), result["record_sha256"])
        self.assertTrue(marker.is_file())

        for path in target.rglob("*"):
            mode = path.stat().st_mode & 0o777
            self.assertEqual(mode, 0o500 if path.is_dir() else 0o400, path)

        invocation = json.loads(
            (target / "functional/run-001/invocation.json").read_text())
        self.assertEqual(invocation["exit_code"], 0)
        self.assertIsNone(invocation["error"])
        self.assertEqual(invocation["argv"][0], record["sandbox"]["path"])
        self.assertEqual(invocation["argv"].count("--dev-bind"), 2)
        self.assertIn("--check-id", invocation["argv"])
        self.assertIn("functional", invocation["argv"])
        self.assertIn("--attempt-id", invocation["argv"])
        self.assertIn("--repetition", invocation["argv"])
        self.assertEqual(invocation["env"]["CUDA_VISIBLE_DEVICES"], "0,1")
        self.assertIn("--unshare-net", invocation["argv"])
        self.assertEqual(invocation["cwd"], str(target / "functional/run-001"))

    def test_existing_output_is_never_overwritten(self):
        target = self.prepare_target()
        before = tree_hash(target)
        result = self.run_target(expected=2, output=target)
        self.assertIn("already exists", result.stderr)
        self.assertEqual(tree_hash(target), before)

    def test_expired_bridge_deadline_prevents_launch(self):
        self.prepare_freeze()
        self.make_candidate()
        marker = self.root / "must-not-run"
        self.write_binding(self.make_collector(marker), self.make_bwrap())
        result = self.run_target(expected=2, env={"MODELADAPTER_TARGET_DEADLINE": "1"})
        self.assertIn("budget exhausted before GPU guard", result.stderr)
        self.assertFalse(marker.exists())
        self.assertFalse((self.root / "target-evidence").exists())

    def test_busy_gpu_guard_blocks_publication(self):
        self.prepare_freeze()
        self.make_candidate()
        collector = self.make_collector(self.root / "should-not-run")
        bwrap = self.make_bwrap()
        self.write_binding(collector, bwrap)
        output = self.root / "busy-target"
        self.write_gpu_stub(
            "0,GPU-fixture-zero,0,8192,8192,75\n"
            "1,GPU-fixture-one,8192,16384,24576,0")
        result = self.run_target(expected=2, output=output)
        self.assertIn("busy", result.stderr.lower())
        self.assertFalse(output.exists())
        self.assertFalse((self.root / "should-not-run").exists())

    def test_declared_numeric_repetitions_are_collected(self):
        self.task["comparison"]["target_repetitions"] = 2
        self.save()
        self.prepare_freeze()
        self.make_candidate()
        collector = self.make_collector()
        bwrap = self.make_bwrap()
        self.write_binding(collector, bwrap,
                           repetitions={"functional": 1, "data": 1, "numerics": 2})
        self.run_target()
        record = json.loads((self.target / "target-record.json").read_text())
        self.assertEqual(set(record["invocations"]["numerics"]), {"run-001", "run-002"})
        self.assertIn("numerics/run-002/metrics.jsonl", record["artifacts"])
        self.assertNotIn("data/run-002/data.json", record["artifacts"])

    def test_output_must_not_overlap_the_candidate_or_freeze(self):
        self.prepare_freeze()
        self.make_candidate()
        collector = self.make_collector()
        bwrap = self.make_bwrap()
        self.write_binding(collector, bwrap)
        for output in (self.candidate / "evidence", self.frozen / "evidence"):
            with self.subTest(output=output):
                result = self.run_target(expected=2, output=output)
                self.assertIn("overlaps", result.stderr)
                self.assertFalse(output.exists())

    def test_output_must_not_overlap_the_judge_root(self):
        self.prepare_freeze()
        self.make_candidate()
        collector = self.make_collector()
        bwrap = self.make_bwrap()
        self.write_binding(collector, bwrap)
        judge = self.root / "judge"
        judge.mkdir()
        output = judge / "target"
        result = self.run_target(expected=2, output=output,
                                 env={"MODELADAPTER_JUDGE_ROOT": str(judge)})
        self.assertIn("overlaps the Judge root", result.stderr)
        self.assertFalse(output.exists())
