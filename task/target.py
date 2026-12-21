"""Execute a frozen BASE task on an explicit GPU allocation and publish TARGET evidence.

The Task layer owns execution: it verifies the freeze and the owner-reviewed
binding, takes the allocation guard snapshot, runs the collector in a pinned
sandbox and atomically publishes raw artifacts plus ``target-record.json``.
The Judge owns interpretation and never launches a collector in this mode.
"""

import os
import re
import signal
import stat
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from task import SCHEMA_VERSION, TaskError, freeze
from task.gpu_sandbox import GpuSandbox
from task.preflight import fingerprint, overlaps, sha256_file
from task.runner import check_gpu_launch, decode_json
from task.schema import canonical, digest, fields, integer, number, require, text


BINDING_VERSION = "1"
RECORD_VERSION = "1"
MAX_ARTIFACT_BYTES = 1024 * 1024
EXPECTED_FIELDS = ("registry", "schema", "dataset", "model", "trainer", "builder", "sampler")
CHECKS = ("functional", "data", "numerics")
ARTIFACTS = {
    "functional": ("functional.json",),
    "data": ("data.json", "samples.json"),
    "numerics": ("effective.json", "samples.json", "metrics.jsonl"),
}
IDENTIFIER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}")


def _sha256(value: object, name: str) -> str:
    require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value), f"invalid {name}")
    return value


def _identifier(value: object, name: str) -> str:
    require(isinstance(value, str) and IDENTIFIER.fullmatch(value), f"invalid {name}")
    return value


def _read_json(path: Path, name: str) -> dict:
    try:
        value = decode_json(path.read_text())
    except (OSError, ValueError) as exc:
        raise TaskError(f"missing or invalid {name}: {path}: {exc}") from exc
    require(isinstance(value, dict), f"{name} must be a JSON object: {path}")
    return value


def _canonical_path(value: object, name: str, *, directory: bool = False) -> Path:
    raw = Path(text(value, name))
    require(raw.is_absolute(), f"{name} must be an absolute path")
    try:
        resolved = raw.resolve(strict=True)
    except OSError as exc:
        raise TaskError(f"missing {name}: {raw}") from exc
    require(resolved == raw, f"{name} must be a canonical path: {raw}")
    require(resolved.is_dir() if directory else resolved.is_file(),
            f"{name} must be a {'directory' if directory else 'file'}: {raw}")
    return resolved


@dataclass(frozen=True)
class TargetBinding:
    path: Path
    task_id: str
    frozen: Path
    freeze_digest: str
    candidate: Path
    candidate_fingerprint: str
    candidate_id: str
    collector: Path
    collector_sha256: str
    sandbox: GpuSandbox
    gpu_indices: tuple[str, ...]
    gpu_uuids: tuple[str, ...]
    min_free_memory_mib: int
    expected: dict[str, str]
    repetitions: dict[str, int]


def load_binding(path: Path, *, frozen: Path, contract: dict) -> TargetBinding:
    binding_path = _canonical_path(str(path), "TARGET binding")
    document = _read_json(binding_path, "TARGET binding")
    fields(document, "TARGET binding",
           ("schema_version", "task_id", "frozen", "freeze_digest", "candidate",
            "candidate_id", "collector", "sandbox", "gpu", "expected", "repetitions"))
    require(document["schema_version"] == BINDING_VERSION, "unsupported TARGET binding schema_version")
    task_id = _identifier(document["task_id"], "TARGET binding task_id")
    require(task_id == contract["task_id"], "TARGET binding task_id does not match the freeze")
    bound_frozen = _canonical_path(document["frozen"], "TARGET binding frozen", directory=True)
    require(bound_frozen == frozen, "TARGET binding frozen path does not match --frozen")
    freeze_digest = _sha256(document["freeze_digest"], "TARGET binding freeze_digest")

    candidate = document["candidate"]
    fields(candidate, "TARGET binding candidate", ("path", "sha256"))
    candidate_path = _canonical_path(candidate["path"], "TARGET binding candidate.path", directory=True)
    candidate_fingerprint = _sha256(candidate["sha256"], "TARGET binding candidate.sha256")
    require(fingerprint(candidate_path) == candidate_fingerprint,
            "TARGET binding candidate fingerprint does not match the snapshot")
    if "placement" in contract:
        from task.placement import verify
        verify(candidate_path, contract)
    candidate_id = _identifier(document["candidate_id"], "TARGET binding candidate_id")

    collector = document["collector"]
    fields(collector, "TARGET binding collector", ("path", "sha256"))
    collector_path = _canonical_path(collector["path"], "TARGET binding collector.path")
    collector_sha256 = _sha256(collector["sha256"], "TARGET binding collector.sha256")
    require(sha256_file(collector_path) == collector_sha256,
            "TARGET binding collector digest does not match the file")

    sandbox = GpuSandbox.bind(document["sandbox"])
    require(not overlaps(sandbox.executable, candidate_path),
            "TARGET sandbox must be outside the candidate snapshot")
    sandbox.verify()

    gpu = document["gpu"]
    fields(gpu, "TARGET binding gpu", ("visible_devices", "selected_uuids", "min_free_memory_mib"))
    visible = gpu["visible_devices"]
    require(isinstance(visible, list) and bool(visible) and
            all(isinstance(value, str) and value.isdigit() for value in visible),
            "TARGET binding gpu.visible_devices must name integer selectors")
    gpu_indices = tuple(str(int(value)) for value in visible)
    require(len(gpu_indices) == len(set(gpu_indices)),
            "TARGET binding gpu.visible_devices contains duplicates")
    require(len(gpu_indices) == contract["budget"]["gpus"],
            "TARGET binding gpu.visible_devices must match budget.gpus")
    require(len(gpu_indices) == contract["training"]["world_size"],
            "TARGET binding gpu.visible_devices must match training.world_size")
    selected = gpu["selected_uuids"]
    require(isinstance(selected, list) and bool(selected) and
            all(isinstance(value, str) and bool(value) for value in selected),
            "TARGET binding gpu.selected_uuids must name physical GPUs")
    gpu_uuids = tuple(selected)
    require(len(gpu_uuids) == len(set(gpu_uuids)),
            "TARGET binding gpu.selected_uuids contains duplicates")
    require(len(gpu_uuids) == len(gpu_indices),
            "TARGET binding gpu.selected_uuids must name one physical GPU per selector")
    min_free = integer(gpu["min_free_memory_mib"], "TARGET binding gpu.min_free_memory_mib", 1)

    expected = document["expected"]
    fields(expected, "TARGET binding expected", EXPECTED_FIELDS)
    for key, value in expected.items():
        text(value, f"TARGET binding expected.{key}")

    repetitions = document["repetitions"]
    fields(repetitions, "TARGET binding repetitions", CHECKS)
    for name in CHECKS:
        integer(repetitions[name], f"TARGET binding repetitions.{name}", 1)
    return TargetBinding(binding_path, task_id, bound_frozen, freeze_digest, candidate_path,
                         candidate_fingerprint, candidate_id, collector_path, collector_sha256,
                         sandbox, gpu_indices, gpu_uuids, min_free, dict(expected), dict(repetitions))


def _stop_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def _artifact(path: Path) -> dict:
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and not path.is_symlink() and info.st_nlink == 1,
            f"missing or unsafe TARGET artifact: {path}")
    require(info.st_size <= MAX_ARTIFACT_BYTES,
            f"TARGET artifact exceeds {MAX_ARTIFACT_BYTES} bytes: {path}")
    return {"sha256": sha256_file(path), "size": info.st_size}


def _attempt_id(binding: TargetBinding, check: str, ordinal: int) -> str:
    value = digest({"task_id": binding.task_id, "candidate_id": binding.candidate_id,
                    "candidate_fingerprint": binding.candidate_fingerprint,
                    "check": check, "repetition": ordinal})
    return f"t-{value[:40]}"


def _run_collector(binding: TargetBinding, contract: dict, frozen: Path, check: str,
                   ordinal: int, stage: Path, published: Path,
                   deadline: float) -> tuple[dict[str, dict], dict]:
    output = stage / check / f"run-{ordinal:03d}"
    output.mkdir(mode=0o700, parents=True)
    (output / "runtime").mkdir(mode=0o700)
    attempt_id = _attempt_id(binding, check, ordinal)
    check_args = ["--check-id", check, "--attempt-id", attempt_id, "--repetition", str(ordinal)]
    python = contract["target_env"]["python"]
    argv = binding.sandbox.command(
        python, binding.collector, binding.candidate, frozen / "task.yaml", output,
        [Path(asset["path"]) for asset in contract["assets"].values()],
        check_args, binding.gpu_indices, gpu_uuids=binding.gpu_uuids)
    outer = binding.sandbox.launch_environment(binding.gpu_indices)
    remaining = deadline - time.monotonic()
    require(remaining > 0, "TARGET wall-time budget exhausted before collector launch")
    published_output = published / check / f"run-{ordinal:03d}"
    invocation = {"argv": argv,
                  "cwd": str(published_output),
                  "env": binding.sandbox.environment(binding.gpu_indices),
                  "timeout_seconds": remaining, "exit_code": None, "error": None}
    stdout = (output / "stdout.log").open("xb")
    stderr = (output / "stderr.log").open("xb")
    try:
        try:
            process = subprocess.Popen(argv, cwd=output, env=outer, stdin=subprocess.DEVNULL,
                                       stdout=stdout, stderr=stderr, start_new_session=True)
        except OSError as exc:
            invocation["error"] = f"cannot invoke TARGET sandbox: {exc}"
            raise TaskError(invocation["error"]) from exc
        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            _stop_group(process)
            invocation["error"] = f"TARGET collector timed out after {remaining:.3f}s"
        except BaseException:
            _stop_group(process)
            raise
        else:
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                pass
            else:
                _stop_group(process)
                invocation["error"] = "TARGET collector left descendants running"
        invocation["exit_code"] = process.returncode
    finally:
        stdout.close()
        stderr.close()
    # The command actually ran in the private staging directory.  Publish the
    # equivalent final path so the immutable invocation does not point at a
    # directory that disappears when the staging tree is renamed.
    invocation["argv"] = [str(published_output) if item == str(output) else item
                          for item in invocation["argv"]]
    (output / "invocation.json").write_bytes(canonical(invocation))
    require(invocation["error"] is None and invocation["exit_code"] == 0,
            invocation["error"] or f"TARGET {check} collector exited {invocation['exit_code']}; "
                                   f"evidence: {output}")
    artifacts = {}
    for name in ARTIFACTS[check]:
        relative = (output / name).relative_to(stage).as_posix()
        artifacts[relative] = _artifact(output / name)
    invocations = {f"run-{ordinal:03d}": _artifact(output / "invocation.json")}
    return artifacts, invocations


def _sync_tree(root: Path) -> None:
    for path in root.rglob("*"):
        if path.is_symlink():
            continue
        if path.is_file():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
    for path in [*sorted((p for p in root.rglob("*") if p.is_dir()), reverse=True), root]:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _set_modes(root: Path, *, protected: bool) -> None:
    for path in sorted(root.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        if path.is_symlink():
            continue
        if path.is_dir():
            path.chmod(0o500 if protected else 0o700)
        elif path.is_file():
            path.chmod(0o400 if protected else 0o600)
    root.chmod(0o500 if protected else 0o700)


def _guard(binding: TargetBinding, contract: dict, stage: Path) -> dict:
    inventory = {"visible_devices": list(binding.gpu_indices),
                 "selected_uuids": list(binding.gpu_uuids)}
    evidence = check_gpu_launch(inventory, binding.min_free_memory_mib, stage)
    require(evidence.get("status") == "idle", "TARGET GPU guard did not prove an idle device")
    require(evidence.get("requested_devices") == list(binding.gpu_indices),
            "TARGET GPU guard selectors do not match the binding")
    require(evidence.get("selected_uuids") == list(binding.gpu_uuids),
            "TARGET GPU guard physical devices do not match the binding")
    require(evidence.get("selected_compute_apps") == [],
            "TARGET GPU guard observed a compute process on the selected device")
    require(evidence.get("min_free_memory_mib") == binding.min_free_memory_mib and
            [row["uuid"] for row in evidence.get("selected_rows", [])] == list(binding.gpu_uuids) and
            all(row["memory_free_mib"] >= binding.min_free_memory_mib and
                row["utilization_gpu_percent"] == 0 for row in evidence["selected_rows"]),
            "TARGET GPU guard snapshot does not meet the frozen memory and utilization policy")
    return evidence


def _judge_root(output: Path) -> None:
    value = os.environ.get("MODELADAPTER_JUDGE_ROOT")
    if not value:
        return
    root = Path(value)
    require(root.is_absolute(), "MODELADAPTER_JUDGE_ROOT must be absolute")
    require(not overlaps(output, root.resolve()), f"TARGET output overlaps the Judge root: {output}")


def target(frozen_path: Path, binding_path: Path, output_path: Path) -> dict:
    frozen = Path(frozen_path)
    require(frozen.is_absolute() and frozen.resolve(strict=True) == frozen,
            "--frozen must be an absolute canonical path")
    frozen_record = freeze.verify(frozen)
    contract = _read_json(frozen / "task.yaml", "frozen contract")
    require(contract["evidence_kind"] == "official_base",
            "formal TARGET execution requires evidence_kind: official_base")
    require(contract["schema_version"] == SCHEMA_VERSION,
            "formal TARGET execution requires the current frozen contract")
    require(contract["budget"]["gpus"] > 0,
            "formal TARGET execution requires a positive GPU allocation")
    binding = load_binding(binding_path, frozen=frozen, contract=contract)
    require(binding.freeze_digest == sha256_file(frozen / "freeze.json"),
            "TARGET binding freeze_digest does not match the frozen record")
    require(binding.min_free_memory_mib == contract["budget"]["min_free_memory_mib"],
            "TARGET binding min_free_memory_mib differs from the frozen budget")
    require(binding.repetitions["functional"] == 1 and binding.repetitions["data"] == 1,
            "TARGET binding must declare exactly one functional and one data run")
    require(binding.repetitions["numerics"] == contract["comparison"]["target_repetitions"],
            "TARGET binding numerics repetitions differ from the frozen comparison")

    output = Path(output_path)
    require(output.is_absolute(), "--output must be an absolute path")
    require(not output.is_symlink() and not output.exists(),
            f"TARGET output already exists (possibly incomplete): {output}; use a new directory")
    output = output.resolve()
    require(output != output.parent, "TARGET output must name a directory")
    require(not overlaps(output, binding.candidate), f"TARGET output overlaps the candidate snapshot: {output}")
    require(not overlaps(output, frozen), f"TARGET output overlaps the frozen record: {output}")
    _judge_root(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    lock = output.parent / f".{output.name}.lock"
    try:
        lock.mkdir(mode=0o700)
    except FileExistsError as exc:
        raise TaskError(f"competing or interrupted TARGET lock: {lock}; inspect it, do not auto-retry") from exc
    stage = None
    try:
        stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.preparing-", dir=output.parent))
        (lock / "owner.json").write_bytes(canonical({"pid": os.getpid(), "staging": str(stage)}))
        started = time.monotonic()
        budget = contract["budget"]
        deadline = started + min(budget["max_wall_seconds"], budget["max_gpu_hours"] * 3600 / budget["gpus"])
        if "MODELADAPTER_TARGET_DEADLINE" in os.environ:
            cutoff = number(float(os.environ["MODELADAPTER_TARGET_DEADLINE"]), "TARGET deadline")
            deadline = min(deadline, started + cutoff - time.time())
        require(deadline > started, "TARGET budget exhausted before GPU guard")
        guard = _guard(binding, contract, stage)
        artifacts: dict[str, dict] = {}
        invocations: dict[str, dict] = {}
        for check in CHECKS:
            invocations[check] = {}
            for ordinal in range(1, binding.repetitions[check] + 1):
                raw, invocation = _run_collector(binding, contract, frozen, check, ordinal,
                                                 stage, output, deadline)
                artifacts.update(raw)
                invocations[check].update(invocation)
        require(time.monotonic() <= deadline, "TARGET exceeded time budget")
        binding.sandbox.verify()
        record = {
            "schema_version": RECORD_VERSION,
            "task_id": contract["task_id"],
            "frozen": str(frozen),
            "freeze_digest": binding.freeze_digest,
            "contract_digest": frozen_record["contract_digest"],
            "candidate_id": binding.candidate_id,
            "candidate_fingerprint": binding.candidate_fingerprint,
            "collector": {"path": str(binding.collector), "sha256": binding.collector_sha256},
            "sandbox": binding.sandbox.record(),
            "gpu": {"visible_devices": list(binding.gpu_indices),
                    "selected_uuids": list(binding.gpu_uuids),
                    "min_free_memory_mib": binding.min_free_memory_mib},
            "gpu_guard": {"path": "gpu-guard.json", **_artifact(stage / "gpu-guard.json")},
            "repetitions": binding.repetitions,
            "artifacts": dict(sorted(artifacts.items())),
            "invocations": {check: dict(sorted(values.items()))
                            for check, values in invocations.items()},
        }
        payload = canonical(record)
        require(len(payload) <= MAX_ARTIFACT_BYTES, "target-record.json exceeds the Judge size limit")
        (stage / "target-record.json").write_bytes(payload)
        _sync_tree(stage)
        _set_modes(stage, protected=True)
        require(not output.is_symlink() and not output.exists(),
                f"TARGET output appeared during preparation: {output}")
        require(time.monotonic() <= deadline, "TARGET budget expired before publication")
        os.rename(stage, output)
        directory = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return {"status": "TARGET_READY", "task_id": contract["task_id"],
                "target": str(output), "record_sha256": sha256_file(output / "target-record.json"),
                "evidence_kind": "official_target", "formal_acceptance": False,
                "gpu": record["gpu"], "gpu_guard": record["gpu_guard"]["sha256"]}
    except BaseException as exc:
        if stage is not None and stage.exists():
            try:
                _set_modes(stage, protected=False)
                (stage / "failure.json").write_bytes(canonical({
                    "error": str(exc), "published": False,
                    "failed_at": datetime.now(timezone.utc).isoformat()}))
            except OSError:
                pass
            raise TaskError(f"{exc}; unpublished TARGET evidence retained at {stage}") from exc
        raise
    finally:
        owner = lock / "owner.json"
        if owner.exists():
            owner.unlink()
        try:
            lock.rmdir()
        except OSError:
            pass
