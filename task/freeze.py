"""Single-writer, complete-or-absent publication of frozen task records."""

import json
import os
import tempfile
from pathlib import Path

from task import SCHEMA_VERSION, TaskError
from task.preflight import check_identities, freeze_destination, sha256_file
from task.runner import collect, read_json, run_base
from task.schema import canonical, digest, require


def tool_manifest():
    root = Path(__file__).resolve().parent
    return {path.name: sha256_file(path) for path in sorted(root.glob("*.py"))}


def artifact_manifest(root):
    result = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), f"unsafe symlink in frozen artifacts: {path}")
        relative = path.relative_to(root).as_posix()
        if relative in ("freeze.json", "freeze.sha256"):
            continue
        if path.is_dir():
            continue
        require(path.is_file() and path.stat().st_nlink == 1, f"unsafe frozen artifact: {path}")
        result[relative] = {"sha256": sha256_file(path), "size": path.stat().st_size}
    return result


def goal(contract, contract_digest):
    return ("# Frozen Loong-Adaptation task\n\n"
            f"Task: {contract['task_id']}\nModel: {contract['model']}\nScope: {contract['scope']}\n"
            f"Contract SHA-256: {contract_digest}\nEvidence kind: {contract['evidence_kind']}\n\n"
            "Implement the authorized TARGET adaptation and precision alignment. Success requires "
            "all of these checks on the same immutable candidate: " + ", ".join(contract["required_checks"]) + ".\n\n"
            "TARGET binding is pending; Runtime must bind the real framework entrypoint, candidate, "
            "environment and effective configuration before formal acceptance. No fixture, Debug result, "
            "or BASE preparation result is a formal PASS.\n\n"
            "Judge and Workflow bindings are recorded separately. Their deferred status in this freeze "
            "is not permission to skip final acceptance.\n\n"
            "Authoritative expanded contract (do not change rules or BASE; create a new frozen record for changed inputs):\n\n"
            "```json\n" + json.dumps(contract, sort_keys=True, indent=2, ensure_ascii=False) + "\n```\n").encode()


def _sync_tree(root):
    for path in root.rglob("*"):
        if path.is_file():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
    for path in [*sorted((p for p in root.rglob("*") if p.is_dir()), reverse=True), root]:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def publish(contract, output):
    require(contract.get("schema_version") == SCHEMA_VERSION, "unsupported task schema_version")
    output = freeze_destination(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.parent / f".{output.name}.lock"
    try:
        lock.mkdir(mode=0o700)
    except FileExistsError as exc:
        raise TaskError(f"competing or interrupted freeze lock: {lock}; inspect it, do not auto-retry BASE") from exc
    stage = None
    try:
        require(not output.exists(), f"freeze destination already exists (possibly incomplete): {output}; use a new run directory")
        stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.preparing-", dir=output.parent))
        (lock / "owner.json").write_bytes(canonical({"pid": os.getpid(), "staging": str(stage)}))
        check_identities(contract)
        contract_digest = digest(contract)
        (stage / "task.yaml").write_bytes(canonical(contract))  # Canonical JSON is also valid YAML 1.2.
        (stage / "GOAL.md").write_bytes(goal(contract, contract_digest))
        staged = {"schema_version": contract["schema_version"], "scope": contract["scope"],
                  "stages": contract["stages"], "required_checks": contract["required_checks"],
                  "judge": {"status": "deferred", "owner": "judge", "digest": None},
                  "workflow": {"status": "deferred", "owner": "workflow", "digest": None},
                  "target_launch": contract["target_launch"]}
        (stage / "staged-inputs.json").write_bytes(canonical(staged))
        tools = tool_manifest()
        run_base(contract, stage / "baseline", stage / "task.yaml")
        check_identities(contract)
        require(tool_manifest() == tools, "preparation tools changed during BASE execution")
        record = {"schema_version": contract["schema_version"], "task_id": contract["task_id"],
                  "scope": contract["scope"], "contract_digest": contract_digest,
                  "base_assets_digest": digest({"base_paths": contract["base_paths"], "assets": contract["assets"]}),
                  "env_launch_digest": digest({key: contract[key] for key in ("base_env", "target_env", "base_launch", "target_launch")}),
                  "tools": {"runner": tools, "probe": contract["assets"].get("probe"), "judge": staged["judge"]},
                  "workflow": staged["workflow"],
                  "staged_inputs_digest": sha256_file(stage / "staged-inputs.json"),
                  "goal_digest": sha256_file(stage / "GOAL.md"),
                  "artifacts": artifact_manifest(stage)}
        (stage / "freeze.json").write_bytes(canonical(record))
        (stage / "freeze.sha256").write_text(sha256_file(stage / "freeze.json") + "\n")
        verify(stage, check_inputs=True)
        _sync_tree(stage)
        # The sibling mkdir lock serializes cooperating publishers, including empty destinations.
        require(not output.is_symlink() and not output.exists(), f"freeze destination appeared during preparation: {output}")
        os.rename(stage, output)
        directory = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return output
    except BaseException as exc:
        if stage is not None and stage.exists():
            (stage / "failure.json").write_bytes(canonical({"error": str(exc), "published": False}))
            raise TaskError(f"{exc}; unpublished evidence retained at {stage}") from exc
        raise
    finally:
        owner = lock / "owner.json"
        if owner.exists():
            owner.unlink()
        lock.rmdir()


def verify(root, *, check_inputs=True):
    require(root.is_dir() and not root.is_symlink(), f"missing or unsafe frozen directory: {root}")
    record = read_json(root / "freeze.json")
    try:
        expected = (root / "freeze.sha256").read_text().strip()
    except OSError as exc:
        raise TaskError(f"incomplete freeze: missing freeze.sha256 in {root}") from exc
    require(expected == sha256_file(root / "freeze.json"), "freeze.json digest mismatch")
    version = record.get("schema_version")
    require(version == SCHEMA_VERSION, "unsupported frozen schema_version. Verify with the original checkout.")
    require(record.get("artifacts") == artifact_manifest(root), "frozen artifact manifest mismatch (tampering or incomplete freeze)")
    mandatory = {"task.yaml", "GOAL.md", "staged-inputs.json", "baseline/summary.json"}
    require(mandatory <= record["artifacts"].keys(), "incomplete frozen artifact set")
    contract = read_json(root / "task.yaml")
    require(record.get("contract_digest") == digest(contract), "frozen contract digest mismatch")
    require(record.get("goal_digest") == sha256_file(root / "GOAL.md"), "GOAL digest mismatch")
    require(record["tools"]["runner"] == tool_manifest(), "preparation tool digest mismatch")
    summary = read_json(root / "baseline" / "summary.json")
    staged = read_json(root / "staged-inputs.json")
    for name, artifact in (("task.yaml", contract), ("staged-inputs.json", staged), ("baseline/summary.json", summary)):
        require(isinstance(artifact, dict) and artifact.get("schema_version") == version,
                f"frozen schema_version mismatch: {name}")
    repetitions = contract["comparison"]["base_repetitions"]
    require(summary.get("base_invocations") == repetitions and len(summary.get("runs", [])) == repetitions,
            "incomplete BASE run set")
    for index in range(repetitions):
        collect(root / "baseline" / f"run-{index + 1:03d}", contract)
    if check_inputs:
        check_identities(contract)
    return record
