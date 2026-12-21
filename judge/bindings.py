"""Resolve identity references against the protected Runtime records."""

import hashlib
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from task import freeze
from task.preflight import overlaps, readonly_paths, sha256_file
from task.runner import decode_json
from task.schema import digest, fields, integer, require, text

from .model import CHECKS, FINAL, Attempt, Identity, Request, identifier, sha256
from .target import TargetEvidence, load as load_target

RUN_VERSION = "1"
TARGET = "official_target"
FUNCTIONAL_FIELDS = ("registry", "schema", "dataset", "model", "trainer")
DATA_FIELDS = ("builder", "sampler")
MAX_RAW_BYTES = 1024 * 1024


def judge_digest() -> str:
    return digest({p.name: sha256_file(p) for p in sorted(Path(__file__).resolve().parent.glob("*.py"))})


def protected_dir(path: Path, *, create: bool = False) -> Path:
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o022,
            f"directory is not protected: {path}")
    return path


def subdir(root: Path, *parts: str, create: bool = False) -> Path:
    for part in parts:
        root = protected_dir(root / part, create=create)
    return root


def file_info(path: Path, *, protected: bool = False) -> os.stat_result:
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, f"unsafe file: {path}")
    if protected:
        require(info.st_uid == os.geteuid() and not info.st_mode & 0o022, f"file is not protected: {path}")
    return info


def read_bytes(path: Path, *, protected: bool = False) -> bytes:
    info = file_info(path, protected=protected)
    require(info.st_size <= MAX_RAW_BYTES, f"file exceeds {MAX_RAW_BYTES} bytes: {path}")
    with path.open("rb") as stream:
        data = stream.read(MAX_RAW_BYTES + 1)
    require(len(data) <= MAX_RAW_BYTES, f"file exceeds {MAX_RAW_BYTES} bytes: {path}")
    return data


def raw_identity(data: bytes) -> dict:
    return {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def snapshot_digest(root: Path) -> str:
    protected_dir(root)
    manifest = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        require(all(part.casefold() != ".git" for part in relative.parts), f"Git metadata in snapshot: {path}")
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            protected_dir(path)
            manifest[relative.as_posix()] = {"kind": "directory", "mode": stat.S_IMODE(info.st_mode)}
        else:
            file_info(path, protected=True)
            manifest[relative.as_posix()] = {"kind": "file", "sha256": sha256_file(path),
                                             "size": info.st_size, "mode": stat.S_IMODE(info.st_mode)}
    require(any(entry["kind"] == "file" for entry in manifest.values()), "empty candidate snapshot")
    return digest(manifest)


@dataclass(frozen=True)
class Run:
    directory: Path
    frozen: Path
    snapshot: Path
    expected: dict[str, str]
    contract: dict
    attempts: dict[str, Attempt]
    identity: Identity
    mode: str
    target: TargetEvidence


def run_directory(root_value: str, run_id: str) -> Path:
    root = Path(root_value)
    require(root.is_absolute() and root.resolve(strict=True) == root,
            "MODELADAPTER_JUDGE_ROOT must be an absolute canonical path")
    return subdir(protected_dir(root), "runs", run_id)


def load_run(directory: Path, request: Request) -> Run:
    record = decode_json(read_bytes(directory / "run.json", protected=True))
    require(isinstance(record, dict) and record.get("mode") == TARGET,
            "unsupported execution mode: Judge requires official_target")
    stable_fields = ("schema_version", "task_id", "run_id", "mode", "frozen", "freeze_digest",
                     "judge_digest", "workflow_digest", "collector", "expected", "target")
    if "baseline_snapshot_digest" in record:
        sha256(record["baseline_snapshot_digest"], "baseline_snapshot_digest")
        stable_fields += ("baseline_snapshot_digest",)
    fields(record, "run binding", (*stable_fields, "current_candidate", "attempts"))
    require(record["schema_version"] == RUN_VERSION, "unsupported run binding schema_version")
    require(record["task_id"] == request.task_id and record["run_id"] == request.run_id, "run/task identity mismatch")
    require(sha256(record["judge_digest"], "judge_digest") == judge_digest(), "Judge source digest changed")
    sha256(record["workflow_digest"], "workflow_digest")

    candidate = record["current_candidate"]
    fields(candidate, "current_candidate", ("candidate_id", "snapshot_digest"))
    require(candidate["candidate_id"] == request.candidate_id, "requested candidate is not current")
    snapshot = subdir(directory, "snapshots", request.candidate_id)
    require(sha256(candidate["snapshot_digest"], "snapshot_digest") == snapshot_digest(snapshot),
            "current candidate snapshot/manifest changed")

    root = directory.parent.parent
    frozen = Path(text(record["frozen"], "frozen"))
    require(frozen.is_absolute() and frozen.resolve(strict=True) == frozen and not overlaps(frozen, root),
            "freeze must be an absolute canonical path outside the Judge root")
    for name in ("freeze.json", "freeze.sha256", "task.yaml"):
        file_info(frozen / name)
    expected_freeze = sha256(record["freeze_digest"], "freeze_digest")
    # Pin the freeze and contract before probing either Python executable.
    # freeze.json includes the full BASE manifest, so it uses the task file size policy.
    freeze_path = frozen / "freeze.json"
    with freeze_path.open("rb") as stream:
        frozen_bytes = stream.read()
    require(raw_identity(frozen_bytes)["sha256"] == expected_freeze, "protected freeze digest mismatch")
    pinned = decode_json(frozen_bytes)
    raw_contract = read_bytes(frozen / "task.yaml")
    require(raw_identity(raw_contract) == pinned["artifacts"]["task.yaml"], "frozen task artifact digest mismatch")
    contract = decode_json(raw_contract)
    require(contract["evidence_kind"] == "official_base",
            "official_target requires evidence_kind: official_base")
    require(contract["budget"]["gpus"] > 0,
            "official_target requires a positive GPU allocation")
    require(not any(overlaps(root, path) for path in [Path(contract["transplant_path"]), *readonly_paths(contract)]),
            "Judge root overlaps the frozen inputs or the editable TARGET")
    for side in ("base_env", "target_env"):
        env = contract[side]
        executable = Path(env["python"])
        require(str(executable.resolve(strict=True)) == env["resolved_executable"] and
                sha256_file(executable) == env["executable_sha256"], f"frozen executable changed: {side}")
    frozen_record = freeze.verify(frozen)
    require(sha256_file(freeze_path) == expected_freeze, "protected freeze digest changed during verification")
    require(frozen_record["task_id"] == contract["task_id"] == request.task_id, "frozen task identity mismatch")
    require(frozen_record["scope"] == contract["scope"] == "train", "unsupported frozen scope")
    required = contract["required_checks"]
    require(isinstance(required, list) and len(required) == len(CHECKS) + 1 and set(required) == {*CHECKS, FINAL},
            "unsupported frozen train check set")

    collector = directory / "collector.py"
    file_info(collector, protected=True)
    settings = record["collector"]
    fields(settings, "collector", ("sha256", "timeout_seconds"))
    collector_digest = sha256(settings["sha256"], "collector.sha256")
    require(collector_digest == sha256_file(collector), "collector source digest changed")
    timeout = integer(settings["timeout_seconds"], "collector.timeout_seconds", 1)
    require(timeout <= contract["budget"]["max_wall_seconds"], "collector timeout exceeds the frozen wall budget")
    expected = record["expected"]
    fields(expected, "expected observations", (*FUNCTIONAL_FIELDS, *DATA_FIELDS))
    for key, value in expected.items():
        text(value, f"expected.{key}")

    target = load_target(record["target"], judge_root=root, frozen=frozen,
                         freeze_digest=expected_freeze, contract=contract,
                         snapshot=snapshot, collector_digest=collector_digest)
    env_launch = digest({"frozen": frozen_record["env_launch_digest"], "collector": settings,
                         "path": str(collector), "expected": expected, "target": target.record_sha256})
    identity = Identity(request.task_id, request.run_id, contract["scope"], request.candidate_id,
                        digest({**candidate, "env_launch_digest": env_launch}), expected_freeze,
                        frozen_record["base_assets_digest"], env_launch, record["judge_digest"],
                        frozen_record["contract_digest"], digest({key: record[key] for key in stable_fields}))

    attempts = {}
    fields(record["attempts"], "active attempts", (), required)
    for check, value in record["attempts"].items():
        fields(value, f"attempts.{check}", ("attempt_id", "valid_until"))
        attempts[check] = Attempt(identifier(value["attempt_id"], f"{check} attempt_id"),
                                  integer(value["valid_until"], f"{check} valid_until", 1))
    return Run(directory, frozen, snapshot, expected, contract, attempts, identity, TARGET, target)
