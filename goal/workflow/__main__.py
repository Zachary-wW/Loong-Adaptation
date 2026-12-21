"""Run `python -m goal.workflow --help` for the trusted local interface."""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ENTRY = Path(__file__).resolve()
SOURCE = ENTRY.parents[2]

# Clawo invokes the absolute entry point with `-I`, without a candidate import path.
if not __package__:
    sys.path.insert(0, str(SOURCE))

from judge.bindings import FIXTURE, TARGET, judge_digest, run_directory as judge_directory, subdir
from judge.model import identifier, sha256
from task import TaskError, freeze
from task.schema import canonical

from goal.workflow.attempts import Attempts, disposition
from goal.workflow.candidate import capture, inventory
from goal.workflow.guidance import validate_policy
from goal.workflow.io import (RUNNER, Blocked, Clawo, RemoteError, ident, locked, read, require,
                              runner_config, runner_env, safe, save, sha)
from goal.workflow.runtime import fresh, record, runtime
from goal.workflow.spec import CLAWO_INTEGRITY, CLAWO_VERSION, FINAL, STAGES, compile_spec
from goal.workflow.target_bridge import configure as configure_target_bridge, verify as verify_target_bridge

TERMINAL = {"completed", "failed", "cancelled"}


def fingerprint():
    return sha(canonical({p.name: sha(p.read_bytes()) for p in [*ENTRY.parent.glob("*.py"), RUNNER]}))


def run_directory(root, run_id, *, create=False):
    root = safe(Path(root))
    require(run_id not in {"error", "kernel-event", "newListener", "removeListener"}, "reserved Clawo run ID")
    require(root.is_dir() and not root.stat().st_mode & 0o077, "protected root must be private to its owner")
    run_id = identifier(run_id, "run_id")
    return subdir(root, "runs", run_id, create=True) if create else judge_directory(str(root), run_id)


def command(argv, cwd, extra_files):
    require(isinstance(argv, list) and argv and all(isinstance(x, str) and x and "\x00" not in x for x in argv),
            "configured command must be a nonempty argv array")
    require(Path(argv[0]).is_absolute() and Path(argv[0]).is_file(), "command executable must be an absolute file")
    require(isinstance(extra_files, list), "command file bindings must be an array")
    bound = [safe(Path(name)) for name in extra_files]
    require(all(p.is_file() for p in bound), "missing configured command file")
    files = {str(path.absolute()): sha(path.read_bytes()) for path in [*bound, *(cwd / value for value in argv)]
             if path.is_file()}
    return {"argv": argv, "files": files}


def overlaps(a, b):
    return a.is_relative_to(b) or b.is_relative_to(a)


def prepare_candidate(directory, binding, task, collector, expected, sandbox):
    if binding["evidence_kind"] == FIXTURE:
        require(task["evidence_kind"] == FIXTURE and task["budget"]["gpus"] == 0,
                "local fixture requires evidence_kind: local_fixture and zero GPUs")
        require(sandbox is None or isinstance(sandbox, dict), "invalid CPU sandbox")
    else:
        require(binding["evidence_kind"] == TARGET
                and task["evidence_kind"] == "official_base"
                and task["budget"]["gpus"] > 0,
                "managed formal training requires official_base and a positive GPU allocation")
        require("target_bridge" in binding, "formal Workflow lacks a trusted TARGET bridge")
        require(sandbox is None, "official_target Workflow does not use the CPU fixture sandbox")
    frozen = Path(binding["frozen"])
    freeze.verify(frozen)
    require(not any((directory / name).exists() for name in ("run.json", "collector.py", "snapshots")),
            "managed training requires a fresh run directory")
    workspace = Path(task["transplant_path"])
    baseline = inventory(workspace)
    snapshots = subdir(directory, "snapshots", create=True)
    current = capture(workspace, snapshots, baseline, task["write_paths"])
    path = directory / "collector.py"
    with path.open("xb") as stream:
        with collector.open("rb") as source:
            shutil.copyfileobj(source, stream)
    path.chmod(0o400)
    save(directory / "run.json", {"schema_version": "1", "mode": binding["evidence_kind"],
         "task_id": binding["task_id"], "run_id": binding["run_id"], "frozen": str(frozen),
         "freeze_digest": sha((frozen / "freeze.json").read_bytes()), "judge_digest": judge_digest(),
         "workflow_digest": binding["workflow_digest"], "expected": expected,
         "collector": {"sha256": sha(path.read_bytes()), "timeout_seconds": binding["collector_timeout"]},
         "current_candidate": current, "attempts": {},
         **({"baseline_snapshot_digest": current["snapshot_digest"]}
            if binding["evidence_kind"] == TARGET else {}),
         **({"cpu_sandbox": sandbox} if sandbox is not None else {})})
    if "placement" in task:
        binding["placement_digest"] = sha(canonical(task["placement"]))
    binding["workspace_baseline"] = baseline
    binding["write_paths"] = task["write_paths"]


def start(args, directory):
    path = directory / "binding.json"
    require(not path.exists(), "run already bound; use status or resume")
    frozen = safe(Path(args.frozen).resolve(strict=True))
    config = read(Path(args.config).resolve(strict=True))
    require(not ({"judge_argv", "judge_files"} & config.keys()), "Judge command is fixed; remove legacy Judge config")
    root = directory.parent.parent
    task = read(frozen / "task.yaml")
    evidence_kind = TARGET if task["evidence_kind"] == "official_base" else FIXTURE
    binding = {"root": str(root), "run_dir": str(directory), "run_id": args.run_id,
               "task_id": identifier(task["task_id"], "task_id"),
               "frozen": str(frozen), "workflow_digest": fingerprint(),
               "evidence_kind": evidence_kind}
    managed = "collector" in config
    if "rsi_policy" in config:
        require(managed, "RSI hints require a managed candidate")
        binding["rsi_policy"] = validate_policy(config["rsi_policy"])
    checks = task["required_checks"]
    require(task["stages"] == list(STAGES), "only the frozen train workflow is supported")
    checks = [ident(check) for check in checks if check != FINAL]
    cwd = Path(task["transplant_path"]).resolve(strict=True)
    tool_cwd = safe(Path(config.get("tool_cwd", str(SOURCE))))
    scheduler_files = config.get("scheduler_files", [])
    scheduled = config.get("scheduled_checks", [])
    require(isinstance(scheduled, list) and set(scheduled) <= set(checks), "scheduled check is not required")
    scheduler = command(config["scheduler_argv"], tool_cwd, scheduler_files) if scheduled else None
    python = sys.executable
    protected = [root, frozen, tool_cwd, SOURCE, Path(python).resolve(), Path(args.config).resolve()]
    if scheduler:
        protected.extend(Path(p).resolve() for p in scheduler["files"])
    if evidence_kind == TARGET:
        require(managed, "formal TARGET Workflow requires a managed collector")
    if managed:
        collector = safe(Path(config["collector"]["path"]))
        require(collector.is_file(), "missing trusted collector")
        protected.append(collector)
        require(not scheduled, "managed CPU training does not submit jobs")
        if evidence_kind == TARGET:
            require("target_bridge" in config,
                    "formal Workflow requires an explicit target_bridge configuration")
            bridge = configure_target_bridge(config["target_bridge"])
            binding["target_bridge"] = bridge
            if bridge["transport"] == "stdio":
                binding["shared_collector"] = str(collector)
            protected.extend(Path(path).resolve() for path in bridge["files"])
            protected.append(Path(bridge["provisioning"]))
            evidence_root = Path(bridge["evidence_root"])
            require(not overlaps(evidence_root, root)
                    and not overlaps(evidence_root, frozen)
                    and not overlaps(evidence_root, cwd),
                    "TARGET evidence root overlaps trusted storage or the candidate")
        else:
            require("target_bridge" not in config,
                    "local fixture Workflow cannot bind a formal TARGET bridge")
    require(not any(overlaps(cwd, p) for p in protected),
            "candidate cwd overlaps trusted inputs or storage")
    budget = task["budget"]
    binding.update({"cwd": str(cwd), "checks": checks,
               "clawo_version": CLAWO_VERSION, "clawo_integrity": CLAWO_INTEGRITY,
               "python": python, "python_digest": sha(Path(python).read_bytes()),
               "entry": str(ENTRY), "engine": config.get("engine", "codex"),
               "tool_cwd": str(tool_cwd), "scheduler_files": scheduler_files,
               "scheduler_argv": scheduler["argv"] if scheduler else [], "scheduler_digest": sha(canonical(scheduler)),
               "scheduled_checks": scheduled,
               "wall_ms": max(1, int(budget["max_wall_seconds"] * 1000)), "repair_limit": budget["max_repair_rounds"],
               "deadline": time.time() + budget["max_wall_seconds"]})
    if not managed:
        with runtime(directory, binding) as (current, _):
            fresh(current)
    runner = runner_config(config)
    require(not any(overlaps(cwd, Path(runner[k])) for k in ("node", "clawo_package")),
            "candidate cwd overlaps Clawo runtime")
    binding["runner"] = runner
    version = subprocess.check_output([runner["node"], "--version"], env=runner_env(), timeout=5)
    require(version.startswith(b"v22."), "requires Node.js 22")
    if managed:
        binding["collector_timeout"] = config["collector"]["timeout_seconds"]
        binding["skills"] = str(SOURCE / "skills")
        prepare_candidate(directory, binding, task, collector, config["expected"], config.get("cpu_sandbox"))
    spec = compile_spec(binding)
    binding["spec_digest"] = sha(canonical(spec))
    binding["final_contract_digest"] = sha(canonical(spec["contract"]))
    clawo = Clawo(binding)
    if evidence_kind == TARGET:
        # Starting or inspecting a run never spends GPU time. The first
        # dispatched verifier binds a TARGET job only after capturing the
        # candidate produced by the preceding Goal.
        save(path, binding)
        with record(directory, binding) as current:
            candidate = current["current_candidate"]
            save(directory / "handoff.json", {
                "stage": "adaptation",
                "run_id": binding["run_id"],
                "candidate_id": candidate["candidate_id"],
                "candidate_digest": candidate["snapshot_digest"],
                "workspace": binding["cwd"],
                "frozen": binding["frozen"],
                "deadline": binding["deadline"],
                "repairs_remaining": binding["repair_limit"],
                "checks": {},
                "target": "unbound",
            })
    else:
        with runtime(directory, binding) as (current, _):
            fresh(current)
            binding["run_binding_digest"] = current.identity.run_binding_digest
        save(path, binding)
        with runtime(directory, binding) as (current, _):
            if managed:
                Attempts(binding).write_handoff(current, "adaptation", {})
    # If the response is lost, never repeat the start for this binding.
    reply = clawo.request("start", spec=spec, cwd=binding["cwd"])
    require(reply.get("runId") == directory.name, "Clawo start returned a different run")
    return {"run_id": directory.name, "state": reply.get("state"), "evidence_kind": binding["evidence_kind"]}


def load(directory):
    binding = read(directory / "binding.json")
    require(binding["run_dir"] == str(directory) and binding["root"] == str(directory.parent.parent)
            and binding["run_id"] == directory.name and binding["clawo_version"] == CLAWO_VERSION
            and binding["clawo_integrity"] == CLAWO_INTEGRITY
            and binding["workflow_digest"] == fingerprint(), "local run binding or Workflow changed")
    if "run_binding_digest" in binding:
        sha256(binding["run_binding_digest"], "run_binding_digest")
    require("run_binding_digest" in binding or binding.get("evidence_kind") == TARGET,
            "local run binding lacks its Judge Runtime identity")
    require(str(ENTRY) == binding["entry"] and sys.executable == binding["python"]
            and sha(Path(sys.executable).read_bytes()) == binding["python_digest"], "Workflow entry or Python changed")
    task = read(Path(binding["frozen"]) / "task.yaml")
    if "workspace_baseline" in binding:
        expected_plan = sha(canonical(task["placement"])) if "placement" in task else None
        require(binding.get("placement_digest") == expected_plan, "frozen placement plan changed")
    expected_mode = TARGET if task.get("evidence_kind") == "official_base" else FIXTURE
    require(binding.get("evidence_kind") == expected_mode,
            "Workflow evidence mode and checks differ from the frozen task")
    cwd = safe(Path(binding["tool_cwd"]))
    scheduler = command(binding["scheduler_argv"], cwd, binding["scheduler_files"]) if binding["scheduled_checks"] else None
    require(binding["scheduler_digest"] == sha(canonical(scheduler)), "scheduler command changed")
    if binding.get("evidence_kind") == TARGET:
        require(binding.get("write_paths"), "formal Workflow lacked frozen write paths")
        require(verify_target_bridge(binding) == binding.get("target_bridge"),
                "trusted TARGET bridge changed")
    require(runner_config(binding["runner"]) == binding["runner"], "bound Clawo runtime changed")
    return binding


def target_bound(directory, binding):
    with record(directory, binding) as current:
        return "target" in current


def settle_bound_target(binding, directory):
    """Record the Judge identity after a dispatched verifier bound TARGET."""
    if binding.get("evidence_kind") != TARGET:
        return True
    if not target_bound(directory, binding):
        return False
    if "run_binding_digest" not in binding:
        with runtime(directory, binding) as (current, _):
            fresh(current)
            binding["run_binding_digest"] = current.identity.run_binding_digest
        save(directory / "binding.json", binding)
    return True


def checked_state(binding, clawo, *, live=False):
    run, detached = clawo.state(live=live)
    require(not live or not detached, "Clawo verifier owner detached")
    spec = run["spec"]
    expected = compile_spec(binding)
    # Clawo normalizes each contract and writes the run-level cwd into the spec.
    def contract(raw):
        return {k: v for k, v in raw.items() if k != "fixOnFailureRounds" or v != 0}

    def node(raw):
        return {**raw, **({"contract": contract(raw["contract"])} if isinstance(raw.get("contract"), dict) else {})}

    require(run["runId"] == binding["run_id"] and run["cwd"] == binding["cwd"]
            and spec["name"] == expected["name"] and spec.get("maxNodeVisits") == expected["maxNodeVisits"]
            and sha(canonical(contract(spec["contract"]))) == binding["final_contract_digest"]
            and sha(canonical(expected)) == binding["spec_digest"]
            and [node(n) for n in spec["nodes"]] == expected["nodes"], "Clawo run or bound spec differs")
    return run, detached


def placement_status(run, state):
    for stage in STAGES:
        node = stage + "-placement"
        if (run.get("currentNode") or "").startswith(node):
            key = run["nodes"][node].get("evidenceId")
            issue = state.get("placement_checks", {}).get(key, {})
            if issue.get("status") in ("FAIL", "BLOCKED"):
                return {"placement": issue}
    return {}


def handoff(binding, run, detached, attempts, current):
    current_node = run.get("currentNode")
    stage = next((s for s in STAGES if (current_node or "").startswith(s + "-")), None)
    if stage is None and current_node in ("blocked", "final"):
        stage = "precision" if run["nodes"]["precision-goal"]["visits"] else "adaptation"
    verdict = run.get("runContractVerdict") or {}
    accepted = False
    formal = False
    reason = run.get("error") or run.get("outcomeReason")
    if run["state"] in TERMINAL:
        try:
            require(run["state"] == "completed" and run.get("outcome") == "verified"
                    and verdict.get("node") == "final" and verdict.get("passed") is True
                    and verdict.get("evidenceId"), reason or "Clawo did not complete with a passing Final Contract")
            attempts.require_current_draft(current)
            matched = attempts.final_gate_receipts(run, current)
            final = attempts.final_receipt(current, matched, required=True)
            attempts.associate(run, "final", [FINAL], current, node_pass=True,
                               evidence_id=verdict["evidenceId"], receipts={FINAL: final})
            accepted = True
            formal = final.formal_acceptance
        except (Blocked, TaskError, OSError, ValueError, KeyError, TypeError) as exc:
            reason = str(exc)
    checks, remaining = attempts.describe(current)
    if accepted:
        try:
            attempts.check_expiry(current, current.contract["required_checks"])
        except TaskError as exc:
            accepted, reason = False, str(exc)
        else:
            reason = None
    stall = attempts.state.get("repair_stall", {})
    stalled = not accepted and stall.get("candidate_id") == current.identity.candidate_id
    if stalled:
        reason = stall["reason"]
    failure = {c: a["status"] for c, a in checks.items() if c != FINAL and a.get("status") not in (None, "PASS")}
    return {"run_id": binding["run_id"], "task_id": binding["task_id"], "evidence_kind": binding["evidence_kind"],
            "state": run["state"], "outcome": run.get("outcome"), "detached": detached,
            "current_node": current_node, "stage": stage, "current_candidate": {
                k: getattr(current.identity, k) for k in ("candidate_id", "candidate_digest", "env_launch_digest")},
            "checks": checks, "run_contract_verdict": verdict, "accepted": accepted,
            "formal_acceptance": formal, "reason": reason,
            **placement_status(run, attempts.state),
            "actions_remaining": remaining, "route_policy": disposition(failure) if remaining and not stalled else None,
            "seconds_remaining": max(0, binding["deadline"] - time.time())}


def run_command(args):
    directory = run_directory(args.root, args.run_id, create=args.action == "start")
    # A verifier may hold workflow.lock while waiting for its collector. Cancel
    # through the owner independently, without modifying the local attempt ledger.
    if args.action == "cancel":
        binding = load(directory)
        clawo = Clawo(binding)
        run, _ = checked_state(binding, clawo)
        cancelled = run["state"] not in TERMINAL and clawo.request("cancel").get("cancelled") is True
        print(canonical({"run_id": directory.name, "cancelled": cancelled}).decode(), end="")
        return 0 if cancelled else 2
    with locked(directory, "workflow.lock"):
        if args.action == "start":
            print(canonical(start(args, directory)).decode(), end="", flush=True)
            return 0
        binding = load(directory)
        clawo = Clawo(binding)
        try:
            run, detached = checked_state(binding, clawo, live=args.action == "dispatch")
        except RemoteError as exc:
            raise Blocked(f"cannot reconcile Clawo start or state; no new run submitted: {exc}") from exc
        if args.action == "dispatch":
            require(run["state"] == "verifying" and run.get("currentNode") == args.node
                    and run["nodes"][args.node]["state"] == "running", "dispatch is not the active Clawo verifier")
            node = next(n for n in run["spec"]["nodes"] if n["id"] == args.node)
            contract = run["spec"]["contract"] if node["contract"] == "run" else node["contract"]
            require(any(c["spec"]["args"][-2:] == [args.operation, args.check] for c in contract["checks"]),
                    "dispatch is not part of the bound verifier")
            return Attempts(binding).dispatch(run, args.node, args.operation, args.check)
        bound = settle_bound_target(binding, directory)
        if args.action == "resume" and run["state"] not in TERMINAL and detached:
            require(time.time() < binding["deadline"], "workflow wall budget exhausted")
            reply = clawo.request("resume")
            require(reply.get("runId") == binding["run_id"] and not reply.get("contractDrift"), "Clawo resume binding changed")
            run, detached = checked_state(binding, clawo)
        if not bound:
            attempts = read(directory / "attempts.json", missing={})
            target_error = attempts.get("target_error")
            print(canonical({
                "run_id": binding["run_id"],
                "task_id": binding["task_id"],
                "evidence_kind": binding["evidence_kind"],
                "state": run["state"],
                "outcome": run.get("outcome"),
                "detached": detached,
                "current_node": run.get("currentNode"),
                "accepted": False,
                "formal_acceptance": False,
                "reason": target_error or "TARGET is unbound until the first dispatched candidate verifier",
                "checks": {},
                "actions_remaining": binding["repair_limit"] - len(attempts.get("actions", {})),
                **placement_status(run, attempts),
                "seconds_remaining": max(0, binding["deadline"] - time.time()),
            }).decode(), end="", flush=True)
            return 2 if run["state"] in TERMINAL else 0
        with runtime(directory, binding) as (current, _):
            result = handoff(binding, run, detached, Attempts(binding), current)
            print(canonical(result).decode(), end="", flush=True)
            return 2 if run["state"] in TERMINAL and not result["accepted"] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("start", "status", "resume", "cancel"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--root", required=True)
        cmd.add_argument("--run-id", required=True)
        if name == "start":
            cmd.add_argument("--frozen", required=True)
            cmd.add_argument("--config", required=True)
    hidden = sub.add_parser("dispatch", help="internal Clawo verifier entry point")
    for name in ("root", "run_id", "node", "operation", "check"):
        hidden.add_argument(name)
    args = parser.parse_args(argv)
    try:
        return run_command(args)
    except (Blocked, TaskError, OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
