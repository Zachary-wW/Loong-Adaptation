"""Load protected GPU TARGET evidence published by ``python -m task target``.

The Judge never reruns a TARGET collector.  It verifies that the published
record and every raw artifact are still the bytes bound in the record, that
the candidate snapshot is the same candidate named by the Runtime, and that
the allocation guard proved all selected devices were idle.
"""

import hashlib
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

from task.gpu_sandbox import sandbox_protocol
from task.preflight import fingerprint, overlaps, sha256_file
from task.runner import decode_json
from task.schema import digest, fields, integer, require, text


RECORD_VERSION = "1"
MAX_BYTES = 1024 * 1024
RECORD_FIELDS = ("schema_version", "task_id", "frozen", "freeze_digest", "contract_digest",
                 "candidate_id", "candidate_fingerprint", "collector", "sandbox", "gpu",
                 "gpu_guard", "repetitions", "artifacts", "invocations")
CHECK_ARTIFACTS = {
    "functional": ("functional.json",),
    "data": ("data.json", "samples.json"),
    "numerics": ("effective.json", "samples.json", "metrics.jsonl"),
}


def _sha256(value: object, name: str) -> str:
    require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value), f"invalid {name}")
    return value


def _protected_dir(path: Path) -> Path:
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
            and not info.st_mode & 0o022, f"directory is not protected: {path}")
    return path


def _raw_identity(data: bytes) -> dict:
    return {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def _read_bytes(path: Path) -> bytes:
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and not path.is_symlink(),
            f"unsafe TARGET artifact: {path}")
    require(info.st_uid == os.geteuid() and not info.st_mode & 0o022,
            f"TARGET artifact is not protected: {path}")
    require(info.st_size <= MAX_BYTES, f"TARGET artifact exceeds {MAX_BYTES} bytes: {path}")
    data = path.read_bytes()
    require(len(data) == info.st_size, f"TARGET artifact changed while reading: {path}")
    return data


@dataclass(frozen=True)
class TargetEvidence:
    directory: Path
    record: dict
    record_sha256: str
    candidate_id: str
    candidate_fingerprint: str
    repetitions: dict[str, int]
    artifacts: dict[str, dict]
    invocations: dict[str, dict[str, dict]]
    collector: dict
    sandbox: dict
    gpu_guard: dict

    def path(self, relative: str) -> Path:
        return self.directory / relative

    def read_artifact(self, relative: str) -> bytes:
        expected = self.artifacts.get(relative)
        require(expected is not None, f"TARGET artifact is not in the protected record: {relative}")
        data = _read_bytes(self.path(relative))
        require(_raw_identity(data) == expected, f"TARGET artifact digest changed: {relative}")
        return data

    def read_invocation(self, check: str, ordinal: int) -> bytes:
        relative = f"{check}/run-{ordinal:03d}/invocation.json"
        expected = self.invocations[check].get(f"run-{ordinal:03d}")
        require(expected is not None, f"TARGET invocation is not in the protected record: {relative}")
        data = _read_bytes(self.path(relative))
        require(_raw_identity(data) == expected, f"TARGET invocation digest changed: {relative}")
        return data

    def verify(self, snapshot: Path) -> None:
        data = _read_bytes(self.directory / "target-record.json")
        require(_raw_identity(data)["sha256"] == self.record_sha256,
                "TARGET record digest changed")
        require(decode_json(data) == self.record, "TARGET record content changed")
        require(fingerprint(snapshot) == self.candidate_fingerprint,
                "TARGET candidate fingerprint does not match the current snapshot")
        for relative in sorted(self.artifacts):
            self.read_artifact(relative)
        for check, runs in self.invocations.items():
            for key in sorted(runs):
                self.read_invocation(check, int(key[-3:]))
        guard = _read_bytes(self.directory / "gpu-guard.json")
        require(_raw_identity(guard) == {"sha256": self.gpu_guard["sha256"],
                                         "size": self.gpu_guard["size"]},
                "TARGET GPU guard digest changed")
        _guard_semantics(decode_json(guard), self.record["gpu"])
        _pinned_file(self.collector, "TARGET collector")
        _pinned_file(self.sandbox, "TARGET sandbox")


def _pinned_file(value: dict, name: str) -> None:
    path = Path(text(value["path"], f"{name} path"))
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(),
            f"{name} path is not an absolute canonical file")
    require(sha256_file(path) == value["sha256"], f"{name} digest changed")


def _guard_semantics(guard: dict, gpu: dict) -> None:
    require(guard.get("status") == "idle", "TARGET GPU guard did not prove an idle device")
    require(guard.get("requested_devices") == gpu["visible_devices"],
            "TARGET GPU guard selectors do not match the target record")
    require(guard.get("selected_uuids") == gpu["selected_uuids"],
            "TARGET GPU guard UUIDs do not match the target record")
    require(guard.get("min_free_memory_mib") == gpu["min_free_memory_mib"],
            "TARGET GPU guard memory floor does not match the target record")
    require(guard.get("selected_compute_apps") == [],
            "TARGET GPU guard observed a compute process on the selected device")
    rows = guard.get("selected_rows")
    require(isinstance(rows, list) and len(rows) == len(gpu["selected_uuids"]) and
            [row.get("uuid") for row in rows] == gpu["selected_uuids"] and
            all(row.get("memory_free_mib", -1) >= gpu["min_free_memory_mib"] and
                row.get("utilization_gpu_percent") == 0 for row in rows),
            "TARGET GPU guard rows do not meet the memory and utilization policy")


def load(value: dict, *, judge_root: Path, frozen: Path, freeze_digest: str,
         contract: dict, snapshot: Path, collector_digest: str) -> TargetEvidence:
    fields(value, "run target", ("path", "record_sha256", "candidate_id", "candidate_fingerprint"))
    raw_path = Path(text(value["path"], "run target.path"))
    require(raw_path.is_absolute(), "run target.path must be absolute")
    try:
        directory = raw_path.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"missing TARGET evidence directory: {raw_path}") from exc
    require(directory == raw_path, "run target.path must be a canonical path")
    _protected_dir(directory)
    require(not overlaps(directory, judge_root), "TARGET evidence must be outside the Judge root")
    require(not overlaps(directory, frozen), "TARGET evidence must be outside the frozen record")
    require(not overlaps(directory, snapshot), "TARGET evidence must be outside the candidate snapshot")
    record_sha256 = _sha256(value["record_sha256"], "run target.record_sha256")
    candidate_id = text(value["candidate_id"], "run target.candidate_id")
    candidate_fingerprint = _sha256(value["candidate_fingerprint"], "run target.candidate_fingerprint")

    data = _read_bytes(directory / "target-record.json")
    require(_raw_identity(data)["sha256"] == record_sha256, "TARGET record digest mismatch")
    try:
        record = decode_json(data)
    except ValueError as exc:
        raise ValueError(f"invalid TARGET record: {exc}") from exc
    fields(record, "TARGET record", RECORD_FIELDS)
    require(record["schema_version"] == RECORD_VERSION, "unsupported TARGET record schema_version")
    require(record["task_id"] == contract["task_id"], "TARGET record task identity mismatch")
    require(record["frozen"] == str(frozen), "TARGET record frozen path mismatch")
    require(record["freeze_digest"] == freeze_digest, "TARGET record freeze digest mismatch")
    require(record["contract_digest"] == digest(contract), "TARGET record contract digest mismatch")
    require(record["candidate_id"] == candidate_id, "TARGET record candidate_id mismatch")
    require(record["candidate_fingerprint"] == candidate_fingerprint,
            "TARGET record candidate fingerprint mismatch")
    require(fingerprint(snapshot) == candidate_fingerprint,
            "TARGET candidate fingerprint does not match the current snapshot")

    collector = record["collector"]
    fields(collector, "TARGET record collector", ("path", "sha256"))
    _sha256(collector["sha256"], "TARGET record collector.sha256")
    _pinned_file(collector, "TARGET collector")
    require(collector["sha256"] == collector_digest,
            "TARGET record collector does not match the protected run collector")
    sandbox = record["sandbox"]
    protocol = sandbox_protocol(sandbox)
    _sha256(sandbox["sha256"], "TARGET record sandbox.sha256")
    _pinned_file(sandbox, "TARGET sandbox")

    gpu = record["gpu"]
    fields(gpu, "TARGET record gpu", ("visible_devices", "selected_uuids", "min_free_memory_mib"))
    visible = gpu["visible_devices"]
    require(isinstance(visible, list) and bool(visible) and
            all(isinstance(value, str) and value.isdigit() for value in visible),
            "TARGET record gpu.visible_devices must select integer devices")
    visible = [str(int(value)) for value in visible]
    require(len(visible) == len(set(visible)),
            "TARGET record gpu.visible_devices contains duplicates")
    selected = gpu["selected_uuids"]
    require(isinstance(selected, list) and bool(selected) and
            all(isinstance(value, str) and bool(value) for value in selected),
            "TARGET record gpu.selected_uuids must select physical GPUs")
    require(len(selected) == len(set(selected)),
            "TARGET record gpu.selected_uuids contains duplicates")
    require(len(selected) == len(visible),
            "TARGET record gpu.selected_uuids must name one device per selector")
    require(len(visible) == contract["budget"]["gpus"],
            "TARGET record GPU selector count differs from budget.gpus")
    require(len(visible) == contract["training"]["world_size"],
            "TARGET record GPU selector count differs from training.world_size")
    gpu["visible_devices"] = visible
    require(integer(gpu["min_free_memory_mib"], "TARGET record gpu.min_free_memory_mib", 1) ==
            contract["budget"]["min_free_memory_mib"],
            "TARGET record GPU memory floor differs from the frozen budget")

    guard = record["gpu_guard"]
    fields(guard, "TARGET record gpu_guard", ("path", "sha256", "size"))
    require(guard["path"] == "gpu-guard.json", "TARGET gpu_guard path must be gpu-guard.json")
    _sha256(guard["sha256"], "TARGET record gpu_guard.sha256")
    require(integer(guard["size"], "TARGET record gpu_guard.size", 1) <= MAX_BYTES,
            "TARGET GPU guard exceeds the size limit")
    guard_data = _read_bytes(directory / "gpu-guard.json")
    require(_raw_identity(guard_data) == {"sha256": guard["sha256"], "size": guard["size"]},
            "TARGET GPU guard digest mismatch")
    _guard_semantics(decode_json(guard_data), gpu)

    repetitions = record["repetitions"]
    fields(repetitions, "TARGET record repetitions", tuple(CHECK_ARTIFACTS))
    for check in CHECK_ARTIFACTS:
        integer(repetitions[check], f"TARGET record repetitions.{check}", 1)
    require(repetitions["functional"] == 1 and repetitions["data"] == 1,
            "TARGET record must contain one functional and one data run")
    require(repetitions["numerics"] == contract["comparison"]["target_repetitions"],
            "TARGET record numerics repetitions differ from the frozen comparison")

    artifacts = record["artifacts"]
    require(isinstance(artifacts, dict), "TARGET record artifacts must be a mapping")
    expected_artifacts = set()
    invocations = record["invocations"]
    require(isinstance(invocations, dict) and set(invocations) == set(CHECK_ARTIFACTS),
            "TARGET record invocations must cover every check")
    expected_invocations = {}
    for check, names in CHECK_ARTIFACTS.items():
        for ordinal in range(1, repetitions[check] + 1):
            folder = f"{check}/run-{ordinal:03d}"
            expected_artifacts.update(f"{folder}/{name}" for name in names)
            expected_invocations.setdefault(check, set()).add(f"run-{ordinal:03d}")
    require(set(artifacts) == expected_artifacts,
            "TARGET record artifact set is incomplete or contains unexpected paths")
    for relative, identity in artifacts.items():
        fields(identity, f"TARGET record artifacts.{relative}", ("sha256", "size"))
        _sha256(identity["sha256"], f"TARGET record artifacts.{relative}.sha256")
        require(integer(identity["size"], f"TARGET record artifacts.{relative}.size") <= MAX_BYTES,
                f"TARGET artifact exceeds the size limit: {relative}")
    for check, keys in expected_invocations.items():
        values = invocations[check]
        require(isinstance(values, dict) and set(values) == keys,
                f"TARGET record invocations.{check} must contain exactly {sorted(keys)}")
        for key, identity in values.items():
            fields(identity, f"TARGET record invocations.{check}.{key}", ("sha256", "size"))
            _sha256(identity["sha256"], f"TARGET record invocations.{check}.{key}.sha256")
            require(integer(identity["size"], f"TARGET record invocations.{check}.{key}.size") <= MAX_BYTES,
                    f"TARGET invocation exceeds the size limit: {check}/{key}")

    for check in CHECK_ARTIFACTS:
        _protected_dir(directory / check)
        for ordinal in range(1, repetitions[check] + 1):
            _protected_dir(directory / check / f"run-{ordinal:03d}")
    for relative in sorted(expected_artifacts):
        data = _read_bytes(directory / relative)
        require(_raw_identity(data) == artifacts[relative],
                f"TARGET artifact digest changed: {relative}")
    for check, keys in expected_invocations.items():
        for key in sorted(keys):
            data = _read_bytes(directory / check / key / "invocation.json")
            require(_raw_identity(data) == invocations[check][key],
                    f"TARGET invocation digest changed: {check}/{key}/invocation.json")
            if protocol:
                invocation = decode_json(data)
                require(isinstance(invocation, dict) and isinstance(invocation.get("argv"), list)
                        and invocation["argv"][:3] == [sandbox["path"], "--protocol", protocol]
                        and invocation.get("exit_code") == 0 and invocation.get("error") is None,
                        f"TARGET launcher mismatch or failure: {check}/{key}")

    return TargetEvidence(directory, record, record_sha256, candidate_id, candidate_fingerprint,
                          dict(repetitions), dict(artifacts), dict(invocations),
                          dict(collector), dict(sandbox), dict(guard))
