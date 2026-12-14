"""CPU-only fixture for the formal GPU TARGET evidence path.

No GPU is required.  ``nvidia-smi`` is a deterministic stub and the
bubblewrap stub executes the collector on the host with container mount paths
rewritten, so the Task/ Judge behavior can be exercised without hardware.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from task.preflight import fingerprint, sha256_file
from tests.cli_fixture import ROOT, CliFixture


PORTABLE_RUNNER = r'''
"""Test-only launcher that supplies a temporary device root and mount view."""

import json
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

repository, device_root, arguments = sys.argv[1:4]
sys.path.insert(0, repository)
import task.gpu_sandbox as gpu_sandbox

devices = Path(device_root)
devices.mkdir(mode=0o700, parents=True, exist_ok=True)
for name in [*(f"nvidia{index}" for index in range(16)), *gpu_sandbox.AUXILIARY_DEVICES]:
    (devices / name).write_text("")

real_exists = Path.exists
mocked_mounts = {Path("/sys"), Path("/etc/alternatives")}


def exists(path):
    return path in mocked_mounts or real_exists(path)


sys.argv = ["task", *json.loads(arguments)]
with patch.object(gpu_sandbox, "DEVICE_ROOT", devices), \
        patch.object(Path, "exists", exists):
    runpy.run_module("task", run_name="__main__", alter_sys=True)
'''


def portable_target_command(arguments: list[str], device_root: Path) -> list[str]:
    """Build a CPU-test command without adding a production execution mode."""
    if arguments[:1] != ["target"]:
        raise ValueError("the portable TARGET launcher only supports the target command")
    return [sys.executable, "-I", "-B", "-c", PORTABLE_RUNNER, str(ROOT),
            str(device_root), json.dumps(arguments)]


@contextmanager
def existing_test_gpu_mounts():
    """Expose only Linux GPU mount points that the CPU fixture does not need."""
    mocked_mounts = {Path("/sys"), Path("/etc/alternatives")}
    real_exists = Path.exists

    def exists(path):
        return path in mocked_mounts or real_exists(path)

    with patch.object(Path, "exists", exists):
        yield


EXPECTED = {"registry": "fixture", "schema": "Recipe", "dataset": "Dataset", "model": "Model",
            "trainer": "Trainer", "builder": "Builder", "sampler": "StrideSampler"}

BASE = '''\
import argparse
import hashlib
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
for name in ("output", "config", "seed", "start-step", "steps"):
    parser.add_argument("--" + name)
args = parser.parse_args()
out = Path(args.output)
contract = json.loads(Path(os.environ["MODELADAPTER_CONTRACT"]).read_text())
training = contract["training"]
data = Path(args.config).read_bytes()
(out / "effective.json").write_text(json.dumps({
    "training": training, "assets": {"recipe": hashlib.sha256(data).hexdigest()}}))
(out / "samples.json").write_text(json.dumps(training["sample_ids_by_rank"]))
metric = contract["comparison"]["rule"]["metric"]
rows = []
for step in range(int(args.start_step), int(args.start_step) + int(args.steps)):
    for rank in range(training["world_size"]):
        rows.append({"step": step, "rank": rank, "metrics": {metric: 1.0}})
(out / "metrics.jsonl").write_text("".join(json.dumps(row) + "\\n" for row in rows))
'''

COLLECTOR = '''\
import argparse
import hashlib
import json
from pathlib import Path

MARKER = None
if MARKER:
    Path(MARKER).parent.mkdir(parents=True, exist_ok=True)
    Path(MARKER).write_text("collector ran")

parser = argparse.ArgumentParser()
for name in ("snapshot", "output-dir", "contract"):
    parser.add_argument("--" + name, type=Path, required=True)
for name in ("check-id", "attempt-id"):
    parser.add_argument("--" + name, required=True)
parser.add_argument("--repetition", type=int, required=True)
args = parser.parse_args()
recipe_path = args.snapshot / "model/recipe.json"
if not recipe_path.is_file():
    recipe_path = args.snapshot / "recipe.json"
recipe = json.loads(recipe_path.read_text())
contract = json.loads(args.contract.read_text())
training = contract["training"]
out = args.output_dir
if args.check_id == "functional":
    (out / "functional.json").write_text(json.dumps({
        "registry": recipe["registry"], "schema": "Recipe", "dataset": "Dataset",
        "model": "Model", "trainer": "Trainer"}))
elif args.check_id == "data":
    (out / "data.json").write_text(json.dumps({"builder": "Builder", "sampler": "StrideSampler"}))
    (out / "samples.json").write_text(json.dumps(training["sample_ids_by_rank"]))
else:
    (out / "samples.json").write_text(json.dumps(training["sample_ids_by_rank"]))
    assets = {name: hashlib.sha256(Path(value["path"]).read_bytes()).hexdigest()
              for name, value in contract["assets"].items()}
    (out / "effective.json").write_text(json.dumps({"training": training, "assets": assets}))
    metric = contract["comparison"]["rule"]["metric"]
    objective = 1.0 - float(recipe.get("delta", 0.0))
    rows = []
    for step in range(training["start_step"], training["start_step"] + training["steps"]):
        for rank in range(training["world_size"]):
            rows.append({"step": step, "rank": rank, "metrics": {metric: objective}})
    (out / "metrics.jsonl").write_text("".join(json.dumps(row) + "\\n" for row in rows))
'''

GPU_STUB = '''\
#!/bin/dash
case "$*" in
  *memory.used*) printf '%s\\n' "${GPU_ROWS:-0,GPU-fixture-zero,0,8192,8192,0
1,GPU-fixture-one,8192,16384,24576,0}" ;;
  *index,uuid*) printf '%s\\n' "${GPU_UUIDS:-0,GPU-fixture-zero
1,GPU-fixture-one}" ;;
  *compute-apps*) : ;;
esac
'''

BWRAP_HELPER = '''\
import os
import sys

args = sys.argv[1:]
mounts = {}
environment = dict(os.environ)
command = []
index = 0
while index < len(args):
    arg = args[index]
    if arg == "--":
        command = args[index + 1:]
        break
    if arg in ("--ro-bind", "--bind", "--dev-bind", "--ro-bind-try", "--dev-bind-try"):
        mounts[args[index + 2]] = args[index + 1]
        index += 3
    elif arg in ("--symlink", "--setenv"):
        if arg == "--setenv":
            environment[args[index + 1]] = args[index + 2]
        index += 3
    elif arg in ("--dev", "--tmpfs", "--chdir", "--proc", "--cap-drop"):
        index += 2
    elif arg == "--clearenv":
        environment = {}
        index += 1
    else:
        index += 1


def mapped(token):
    for destination in sorted(mounts, key=len, reverse=True):
        if token == destination:
            return mounts[destination]
        if token.startswith(destination + "/"):
            return mounts[destination] + token[len(destination):]
    return token


if not command:
    raise SystemExit("fake bwrap: missing command")
argv = [mapped(token) for token in command]
for name in ("HOME", "XDG_CACHE_HOME"):
    value = environment.get(name)
    if value and value.startswith("/output"):
        environment[name] = mapped(value)
        os.makedirs(environment[name], exist_ok=True)
if environment.get("TMPDIR") == "/tmp":
    environment["TMPDIR"] = os.environ.get("TMPDIR", "/tmp")
os.execvpe(argv[0], argv, environment)
'''


class TargetFixture(CliFixture):
    """CliFixture configured for an official_base v2 freeze with one GPU."""

    def setUp(self):
        super().setUp()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.gpu_stub = self.bin / "nvidia-smi"
        self.write_exec(self.gpu_stub, GPU_STUB)
        self.target_env = {**os.environ,
                           "PATH": str(self.bin) + os.pathsep + os.environ.get("PATH", ""),
                           "MODELADAPTER_PYTHON": sys.executable}
        self.entry.write_text(BASE)
        self.config.write_text(json.dumps({"mode": "ok"}))
        self.task.update({
            "schema_version": "2",
            "evidence_kind": "official_base",
            "metrics": {"objective": {"required": True,
                                      "semantics": "Measured fixture objective"}},
        })
        self.task["assets"] = {"recipe": self.task["assets"]["config"]}
        self.task["base_launch"]["args"][3] = "{recipe}"
        self.task["base_launch"]["env"] = {"CUDA_VISIBLE_DEVICES": "0,1"}
        self.task["base_launch"]["timeout_seconds"] = 2
        for key in ("gradient_capture", "lr_capture"):
            self.task["training"].pop(key)
        self.task["training"].update(world_size=2,
                                     sample_ids_by_rank={"0": ["a", "b"], "1": ["c", "d"]})
        self.task["comparison"] = {
            "base_repetitions": 1, "target_repetitions": 1,
            "rule": {"kind": "absolute_difference", "metric": "objective",
                     "atol": 0.01, "inclusive": True}}
        self.task["budget"] = {"gpus": 2, "min_free_memory_mib": 4096,
                               "max_base_runs": 1, "max_gpu_hours": 1,
                               "max_wall_seconds": 30, "max_repair_rounds": 1}
        self.save()
        self.frozen = None
        self.target = None
        self.binding = None
        self.candidate = None
        self.result = None

    @staticmethod
    def write_exec(path: Path, text: str) -> None:
        path.write_text(text)
        path.chmod(0o755)

    def write_gpu_stub(self, rows: str | None = None, uuids: str | None = None) -> None:
        body = GPU_STUB
        if rows is not None:
            body = body.replace('"${GPU_ROWS:-0,GPU-fixture-zero,0,8192,8192,0\n'
                                '1,GPU-fixture-one,8192,16384,24576,0}"', rows)
        if uuids is not None:
            body = body.replace('"${GPU_UUIDS:-0,GPU-fixture-zero\n'
                                '1,GPU-fixture-one}"', uuids)
        self.write_exec(self.gpu_stub, body)

    def prepare_freeze(self) -> Path:
        self.cli(env=self.target_env)
        self.frozen = self.output
        return self.frozen

    def make_candidate(self, name: str = "candidate") -> Path:
        candidate = self.root / name
        candidate.mkdir()
        (candidate / "recipe.json").write_text(json.dumps(
            {"registry": "fixture", "builder": "native", "sampler": "stride"}))
        self.candidate = candidate
        return candidate

    def make_collector(self, marker: Path | None = None) -> Path:
        body = COLLECTOR
        if marker is not None:
            body = body.replace("MARKER = None", f"MARKER = {str(marker)!r}", 1)
        path = self.root / "collector.py"
        path.write_text(body)
        return path

    def make_bwrap(self) -> Path:
        helper = self.root / "fake_bwrap.py"
        helper.write_text(BWRAP_HELPER)
        # GpuSandbox.verify needs a binary whose ancestors are protected.
        # This container's /tmp is mode 0777 without the sticky bit, so use
        # the conventional sticky /var/tmp for the stub itself.
        protected = Path(tempfile.mkdtemp(
            prefix="loong-adaptation-bwrap-", dir="/var/tmp")).resolve()
        self.addCleanup(shutil.rmtree, protected, True)
        stub = protected / "bwrap"
        self.write_exec(stub, f'#!/bin/dash\nexec "{sys.executable}" "{helper}" "$@"\n')
        return stub

    def write_binding(self, collector: Path, bwrap: Path, candidate: Path | None = None,
                      **overrides) -> Path:
        candidate = candidate or self.candidate
        document = {
            "schema_version": "1",
            "task_id": self.task["task_id"],
            "frozen": str(self.frozen),
            "freeze_digest": sha256_file(self.frozen / "freeze.json"),
            "candidate": {"path": str(candidate), "sha256": fingerprint(candidate)},
            "candidate_id": "c-" + fingerprint(candidate),
            "collector": {"path": str(collector), "sha256": sha256_file(collector)},
            "sandbox": {"path": str(bwrap), "sha256": sha256_file(bwrap)},
            "gpu": {"visible_devices": ["0", "1"],
                    "selected_uuids": ["GPU-fixture-zero", "GPU-fixture-one"],
                    "min_free_memory_mib": 4096},
            "expected": dict(EXPECTED),
            "repetitions": {"functional": 1, "data": 1, "numerics": 1},
        }
        document.update(overrides)
        path = self.root / "target-binding.json"
        path.write_text(json.dumps(document))
        self.binding = path
        return path

    def run_target(self, *, expected: int = 0, output: Path | None = None,
                   env: dict | None = None) -> subprocess.CompletedProcess:
        out = output or (self.root / "target-evidence")
        command = portable_target_command(
            ["target", "--frozen", str(self.frozen), "--binding", str(self.binding),
             "--output", str(out)],
            self.root / "portable-devices")
        result = subprocess.run(
            command,
            cwd=self.root, capture_output=True, text=True, timeout=60,
            env={**self.target_env, **(env or {})})
        self.result = result
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        if expected == 0:
            self.target = out
        return result

    def prepare_target(self, marker: Path | None = None) -> Path:
        self.prepare_freeze()
        self.make_candidate()
        collector = self.make_collector(marker)
        bwrap = self.make_bwrap()
        self.write_binding(collector, bwrap)
        self.run_target()
        return self.target
