"""Opt-in GigaBrain CPU protocol smoke. Default to a deterministic app-server stub."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

from goal.workflow.io import Clawo, read, save
from task.preflight import sha256_file
from task.schema import digest
from tests.cli_fixture import ROOT
from tests.target_fixture import BASE, EXPECTED, TargetFixture


RUN_ID = "gigabrain-cpu"
WRONG = "data/wrong.py"
SOURCE = b"class GigaBrainPolicy:\n    pass\n"
DEPENDENCY = "def score():\n    return 1.0\n"
MODEL = "gpt-6.2-sol"
WALL_SECONDS = 120
BRIDGE = ROOT / "tests/workflow/fixtures/target_bridge.py"


class SmokeInputs(TargetFixture):
    def sandbox_stub(self, name):
        return self.bin / name


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def run_command(argv, *, cwd=ROOT, env=None, expected=0, timeout=30):
    result = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, timeout=timeout)
    check(result.returncode == expected,
          f"{argv}: exit {result.returncode}\n{(result.stdout + result.stderr).decode(errors='replace')}")
    return result.stdout


def module(run_dir, name, *args, env=None, expected=0):
    return run_command([sys.executable, "-B", "-m", name, *map(str, args)],
                       cwd=run_dir / "source", env=env, expected=expected)


def stage_source(run_dir):
    # Workflow requires the candidate to be outside SOURCE. Copy the trusted
    # entry points byte-for-byte so both trees can stay inside the ignored run.
    source = run_dir / "source"
    for name in ("goal", "task", "judge", "scripts", "skills"):
        shutil.copytree(ROOT / name, source / name, ignore=shutil.ignore_patterns("__pycache__"))
    for path in (ROOT / "tests/__init__.py", ROOT / "tests/cli_fixture.py",
                 ROOT / "tests/target_fixture.py", BRIDGE):
        destination = source / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)


def stage_inputs(run_dir):
    root = run_dir / "inputs"
    root.mkdir(mode=0o700)
    fixture = SmokeInputs()
    # Keep the existing fixture assets and stubs under this run for delivery replay.
    storage = SimpleNamespace(name=str(root), cleanup=lambda: None)
    with patch("tests.cli_fixture.tempfile", SimpleNamespace(TemporaryDirectory=lambda **_: storage)):
        fixture.setUp()
    candidate = Path(fixture.task["transplant_path"])
    for name in ("model", "data"):
        (candidate / name).mkdir()
    save(candidate / "model/recipe.json", {"registry": "fixture", "builder": "native", "sampler": "stride"})
    (candidate / "data/README.md").write_text("CPU data package.\n")
    (candidate / "BRIEF.md").write_text("GigaBrain CPU smoke. The supplied registry, builder and sampler "
                                        "are stub inputs. Repair the placement diagnostic only.\n")
    agent = run_dir / "preparation"
    agent.mkdir(mode=0o700)
    dependency = agent / "offline-score.zip"
    (root / "cpu_score.py").write_text(DEPENDENCY)
    fixture.entry.unlink()
    fixture.entry = fixture.base / "train.py"
    fixture.entry.write_text(BASE.replace(
        '{"recipe": hashlib.sha256(data).hexdigest()}',
        '{key: hashlib.sha256(Path(value["path"]).read_bytes()).hexdigest()\n'
        '                         for key, value in contract["assets"].items()}',
    ).replace("metric = contract", """import sys
sys.path.insert(0, contract["assets"]["offline_score"]["path"])
from cpu_score import score
assert score() == 1.0
metric = contract""").replace("{metric: 1.0}", "{metric: score()}"))

    task = fixture.task
    task.update(task_id=RUN_ID, model="GigaBrain CPU smoke",
                write_paths=["model", "data", "WORK_LOG.md"])
    task["assets"].update(config=task["assets"].pop("recipe"),
                          offline_score={"path": str(dependency), "version": "cpu-score-v1"})
    task["base_launch"].update(entrypoint=str(fixture.entry), timeout_seconds=10)
    task["base_launch"]["args"][3] = "{config}"
    task["budget"].update(max_wall_seconds=WALL_SECONDS, max_gpu_hours=0.1)
    for item in ("dataset", "checkpoint", "tokenizer"):
        task["assets"][item] = {"path": str(fixture.asset_root / item), "version": "cpu-input-v1"}
    owner = {key: task[key] for key in (
        "task_id", "model", "scope", "evidence_kind", "landing_dir", "write_paths", "training", "budget")}
    owner.update(base_paths=[str(fixture.base)], transplant_path=str(candidate),
                 ckpt=task["assets"]["checkpoint"]["path"], datasets=task["assets"]["dataset"]["path"],
                 tokenizer=task["assets"]["tokenizer"]["path"], base_env=task["base_env"]["python"],
                 target_env=task["target_env"]["python"], training_config=str(fixture.config),
                 gpu_count=2, agent_model=MODEL,
                 placement={"model_key": "gigabrain_cpu", "paths": {
                     "model": "model", "data": "data", "WORK_LOG.md": "log"}})
    (root / "gpu-bin").write_text(str(fixture.bin) + "\n")
    save(root / "owner.json", owner)
    save(root / "approved-analysis.json", {"schema_version": "1", "task": task,
                                          "approvals": {"budget": True, "contract": True}})
    return fixture


def preparation(run_dir, fixture, *, prepared):
    inputs = run_dir / "inputs"
    agent = run_dir / "preparation"
    dependency = agent / "offline-score.zip"
    frozen = agent / "frozen"
    if not prepared:
        run_command([sys.executable, "-B", "-m", "zipfile", "-c",
                     str(dependency), str(inputs / "cpu_score.py")])
    with zipfile.ZipFile(dependency) as archive:
        check(archive.namelist() == ["cpu_score.py"] and
              archive.read("cpu_score.py") == DEPENDENCY.encode(), "offline dependency differs from owner source")
    # An agent-prepared freeze must match independent preflight of the
    # operator's approved analysis before Workflow consumes it.
    output = run_dir / "approved" if prepared else agent
    output.mkdir(exist_ok=True)
    inspection = output / "inspection"
    formulated = output / "formulated"
    module(run_dir, "goal", "inspect", "--input", inputs / "owner.json", "--output", inspection)
    module(run_dir, "goal", "formulate", "--inspection", inspection,
           "--analysis", inputs / "approved-analysis.json", "--output", formulated)
    task = formulated / "task.yaml"
    if prepared:
        base = json.loads(module(run_dir, "task", "preflight", "--task", task, "--output", output / "preflight",
                                 env=fixture.target_env))
        check(read(frozen / "freeze.json")["contract_digest"] == base["contract_digest"],
              "prepared freeze differs from the approved preflight")
        check(digest(read(frozen / "task.yaml")) == base["contract_digest"],
              "prepared task differs from the approved preflight")
    else:
        module(run_dir, "task", "prepare", "--task", task, "--output", frozen, env=fixture.target_env)
    module(run_dir, "task", "verify", "--frozen", frozen, env=fixture.target_env)
    return frozen


def configure(run_dir, fixture, package, codex):
    judge = run_dir / "judge"
    state = run_dir / "bridge-state"
    evidence = run_dir / "evidence"
    runtime_home = run_dir / "runtime-home"
    scratch = run_dir / "scratch"
    roles = {}
    for number, role in enumerate(("candidate", "launch", "collector", "judge"), 1):
        directory = run_dir / "roles" / role
        directory.mkdir(mode=0o700, parents=True)
        roles[role] = {"uid": 2000 + number, "gid": 3000 + number, "directory": str(directory)}
    for directory in (judge, state, evidence, runtime_home):
        directory.mkdir(mode=0o700)

    node = shutil.which("node")
    check(node, "Node.js 22 must be on PATH")
    preload = Path(__file__).with_name("gigabrain-cpu-goals.mjs")
    node_wrapper = run_dir / "node"
    fixture.write_exec(node_wrapper,
                       f'#!/bin/sh\nif [ "$1" = --version ]; then exec {shlex.quote(node)} --version; fi\n'
                       f'exec {shlex.quote(node)} --import={shlex.quote(preload.as_uri())} "$@"\n')
    launcher = run_dir / "goal-launcher"
    launcher_argv = [sys.executable, "-B", "-m", __spec__.name, "_app_server",
                     str(run_dir), str(codex or "-")]
    fixture.write_exec(launcher, "#!/bin/sh\n"
                       f"export PYTHONPATH={shlex.quote(str(ROOT))}\n"
                       f'exec {shlex.join(launcher_argv)} "$@"\n')

    provisioning = run_dir / "provisioning.json"
    save(provisioning, {"schema_version": "1", "isolation": "externally-provisioned-linux-v1",
                        "operator_uid": os.getuid(), "roles": roles,
                        "launcher": str(launcher), "launcher_sha256": sha256_file(launcher)})
    bwrap = fixture.make_bwrap()
    template = run_dir / "bridge.json"
    source = run_dir / "source"
    bridge = source / BRIDGE.relative_to(ROOT)
    save(template, {"repository": str(source), "env": {
                        key: fixture.target_env[key] for key in ("PATH", "MODELADAPTER_PYTHON")},
                    "sandbox": {"path": str(bwrap), "sha256": sha256_file(bwrap)},
                    "gpu": {"visible_devices": ["0", "1"],
                            "selected_uuids": ["GPU-fixture-zero", "GPU-fixture-one"],
                            "min_free_memory_mib": 4096}})
    config = run_dir / "workflow.json"
    save(config, {"node": str(node_wrapper), "clawo_package": str(package), "engine": "codex",
                  "collector": {"path": str(fixture.make_collector()), "timeout_seconds": 10},
                  "expected": dict(EXPECTED),
                  "target_bridge": {"argv": [str(Path(sys.executable).resolve()), "-I", "-B", str(bridge),
                                             "--state", str(state),
                                             "--template", str(template)],
                                    "transport": "stdio", "files": [str(bridge), str(template)],
                                    "provisioning": str(provisioning), "evidence_root": str(evidence),
                                    "timeout_seconds": 20}})
    env = {**os.environ, "HOME": str(runtime_home), "TMPDIR": str(scratch),
           "XDG_CONFIG_HOME": str(runtime_home), "XDG_CACHE_HOME": str(runtime_home),
           "XDG_STATE_HOME": str(runtime_home), "XDG_DATA_HOME": str(runtime_home)}
    if codex:
        env["CODEX_HOME"] = os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))
    return judge, config, env


def app_server(run_dir, codex, argv):
    handoff = read(run_dir / "judge" / "runs" / RUN_ID / "handoff.json")
    check(handoff["placement"]["signal"] == "misplaced_model" and handoff["placement"]["path"] == WRONG
          and handoff["repairs_remaining"] == 0, "expected the trusted placement repair handoff")
    check(argv[1:4] == ["app-server", "--listen", "stdio://"], "expected Clawo Codex app-server through stdio")
    # Exclusive creation also bounds Clawo recovery attempts to one app-server.
    with (run_dir / "app-server-invocation.json").open("x") as marker:
        json.dump({"mode": "stub" if codex == "-" else "live", "model": MODEL, "effort": "high"}, marker)
    save(run_dir / "repair-handoff.json", handoff)
    if codex != "-":
        config = [f'model="{MODEL}"', 'model_reasoning_effort="high"',
                  "sandbox_workspace_write.network_access=false",
                  "sandbox_workspace_write.writable_roots=[]",
                  "sandbox_workspace_write.exclude_tmpdir_env_var=true",
                  "sandbox_workspace_write.exclude_slash_tmp=true",
                  "features.multi_agent=false", "mcp_servers={}"]
        overrides = [arg for item in config for arg in ("-c", item)]
        os.execv(codex, [codex, *overrides, *argv[1:]])

    thread_id = "00000000-0000-4000-8000-000000000001"
    goal = None
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        method = request["method"]
        params = request.get("params", {})
        response = {}
        if method == "thread/start":
            response = {"thread": {"id": thread_id}, "model": MODEL, "reasoningEffort": "high"}
        elif method == "thread/goal/set":
            check("objective" in params and "handoff.json" in params["objective"] and
                  "placement" in params["objective"], "expected bounded repair objective")
            Path(handoff["placement"]["path"]).rename("model/implementation.py")
            goal = {"threadId": thread_id, "objective": params["objective"],
                    "status": "complete", "tokensUsed": 0, "timeUsedSeconds": 0}
            response = {"goal": goal}
        elif method == "thread/goal/get":
            response = {"goal": goal}
        elif method == "config/read":
            response = {"config": {}}
        else:
            check(method in {"initialize", "thread/settings/update", "thread/name/set"},
                  f"unexpected Codex app-server request {method}")
        print(json.dumps({"id": request["id"], "result": response}), flush=True)


def workflow(run_dir, frozen, judge, config, env):
    directory = judge / "runs" / RUN_ID
    common = ("--root", judge, "--run-id", RUN_ID)
    started = json.loads(module(run_dir, "goal.workflow", "start", *common, "--config", config, "--frozen", frozen, env=env))
    check(started["evidence_kind"] == "official_target", started)
    owner = Clawo(read(directory / "binding.json"))
    deadline = time.monotonic() + WALL_SECONDS + 10
    while time.monotonic() < deadline:
        state, _ = owner.state()
        if state["state"] in {"completed", "failed", "cancelled"} and not (directory / "runner.sock").exists():
            break
        time.sleep(0.25)
    else:
        module(run_dir, "goal.workflow", "cancel", *common, env=env)
        raise RuntimeError("Workflow reached its deadline")
    verified = (state["state"] == "completed" and state["outcome"] == "verified"
                and state["runContractVerdict"]["passed"])
    status = json.loads(module(run_dir, "goal.workflow", "status", *common, env=env, expected=0 if verified else 2))
    save(run_dir / "workflow-status.json", status)
    check(verified and status["accepted"] and status["formal_acceptance"], status)
    attempts = read(directory / "attempts.json")
    failed = {key: value for key, value in attempts["placement_checks"].items() if value["status"] == "FAIL"}
    key, = failed
    failure = failed[key]
    check(failure["signal"] == "misplaced_model" and failure["path"] == WRONG
          and attempts["actions"] == {key: "repair-placement"}, attempts)
    visits = [json.loads(line) for line in (directory / "goal-visits.jsonl").read_text().splitlines()]
    check(visits == [{"node": "adaptation-goal", "visit": 1}, {"node": "adaptation-goal", "visit": 2},
                     {"node": "precision-goal", "visit": 1}], visits)
    run = read(directory / "run.json")
    candidate = run["current_candidate"]["candidate_id"]
    job, = attempts["jobs"].values()
    check(job["candidate_id"] == candidate and job["status"] == "succeeded" and job["cleaned"], job)
    rejected = "c-" + failure["draft_digest"]
    check(not (directory / "snapshots" / rejected).exists() and not (directory / "receipts" / rejected).exists(),
          "placement-rejected draft was published")
    return directory, run


def export(run_dir, frozen, directory, run, env, *, defer):
    snapshot = directory / "snapshots" / run["current_candidate"]["candidate_id"]
    baseline = directory / "snapshots" / ("c-" + run["baseline_snapshot_digest"])
    implementation, = [path for path in (snapshot / "model").rglob("*.py")
                       if path.read_bytes() == SOURCE and not (baseline / path.relative_to(snapshot)).exists()]
    check(not (snapshot / WRONG).exists(), "seeded source remains in the data package")
    patch_path = run_dir / "candidate.patch"
    git_env = {**env, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
    patch_path.write_bytes(run_command(["git", "diff", "--no-index", "--no-ext-diff", "--no-textconv",
                                        "--", "/dev/null", str(implementation.relative_to(snapshot))], cwd=snapshot, env=git_env, expected=1))
    invocation = read(run_dir / "app-server-invocation.json")
    metadata = run_dir / "delivery-metadata.json"
    save(metadata, {"schema_version": "1", "title": "GigaBrain synthetic CPU Workflow smoke",
                    "summary": f"Synthetic CPU evidence. Placement repair used the {invocation['mode']} Codex app-server.",
                    "limitations": ["BASE and TARGET metrics and GPU inventory are deterministic CPU stubs.",
                                    "The candidate launcher and bridge use one local UID.",
                                    "This result provides no evidence of model training or GPU acceptance."]})
    delivery = (run_dir / "preparation" if defer else run_dir) / "delivery"
    # The delivery temp tree is inside our enclosing worktree. Make git apply
    # treat its cwd as a standalone tree, as it does under a system temp root.
    git = shutil.which("git")
    check(git, "git is required for delivery")
    export_bin = run_dir / "delivery-bin"
    export_bin.mkdir()
    git_wrapper = export_bin / "git"
    git_wrapper.write_text('#!/bin/sh\nexport GIT_CEILING_DIRECTORIES="${PWD%/*}"\n'
                           f'exec {shlex.quote(git)} "$@"\n')
    git_wrapper.chmod(0o700)
    export_env = {**env, "PATH": str(export_bin) + os.pathsep + env["PATH"]}
    command = [sys.executable, "-B", "-m", "scripts.delivery", "export", "--frozen", frozen,
               "--target", run["target"]["path"], "--judge-run", directory, "--patch", patch_path,
               "--output", delivery, "--baseline", baseline, "--snapshot", snapshot, "--metadata", metadata]
    temporary = delivery.parent / "export-tmp" if defer else Path(env["TMPDIR"])
    temporary.mkdir(mode=0o700, exist_ok=True)
    shell = run_dir / "export.sh"
    script = shell.with_suffix(".new")
    script.write_text("#!/bin/sh\nset -eu\n"
                     f"cd {shlex.quote(str(run_dir / 'source'))}\n"
                     f"export TMPDIR={shlex.quote(str(temporary))}\n"
                     f"export PATH={shlex.quote(export_env['PATH'])}\n"
                     f"exec {shlex.join(list(map(str, command)))}\n")
    script.chmod(0o700)
    script.rename(shell)
    if defer:
        return shell
    result = json.loads(run_command([str(shell)], env=env))
    save(run_dir / "delivery-status.json", result)
    check(result["status"] == "READY", result)
    report = delivery / "report/adaptation-report.md"
    check(report.is_file() and "synthetic CPU Workflow smoke" in report.read_text(), "CPU delivery report missing")
    return report


def main():
    if sys.argv[1:2] == ["_app_server"]:
        app_server(Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="fresh directory inside runs/")
    parser.add_argument("--clawo-package", type=Path, required=True)
    parser.add_argument("--codex", type=Path, help="opt in to one real app-server process")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--stage-only", action="store_true", help="write owner inputs for agent preparation")
    stage.add_argument("--prepared", action="store_true", help="verify agent preparation and defer delivery export")
    options = parser.parse_args()
    root = options.output.resolve()
    check(root.is_relative_to(ROOT / "runs") and root != ROOT / "runs", "output must be inside repo runs/")
    package = options.clawo_package.resolve(strict=True)
    codex = options.codex.resolve(strict=True) if options.codex else None
    scratch = root / "scratch"
    if not options.prepared:
        root.mkdir(mode=0o700, parents=True)
        scratch.mkdir(mode=0o700)
    os.environ["TMPDIR"] = str(scratch)
    tempfile.tempdir = str(scratch)
    if options.prepared:
        fixture = SmokeInputs()
        fixture.root = root / "inputs"
        fixture.bin = Path((fixture.root / "gpu-bin").read_text().strip())
        check(fixture.bin.resolve() == fixture.bin and fixture.bin.parent == fixture.root
              and (fixture.bin / "nvidia-smi").is_file(), "staged GPU simulator path is invalid")
        fixture.target_env = {**os.environ, "PATH": str(fixture.bin) + os.pathsep + os.environ["PATH"],
                              "MODELADAPTER_PYTHON": sys.executable}
    else:
        stage_source(root)
        fixture = stage_inputs(root)
        if options.stage_only:
            print(f"Owner inputs {root / 'inputs'}")
            return
    frozen = preparation(root, fixture, prepared=options.prepared)
    print("Inspect, formulate and CPU BASE prepare passed.", flush=True)
    judge, config, env = configure(root, fixture, package, codex)
    # Clawo.state uses the same runner environment as the CLI subprocesses.
    with patch.dict(os.environ, env):
        directory, run = workflow(root, frozen, judge, config, env)
    print("Placement repair, CPU TARGET and Final Contract passed.", flush=True)
    result = export(root, frozen, directory, run, env, defer=options.prepared)
    print(f"Run delivery export with {result}" if options.prepared else f"CPU delivery report {result}")


if __name__ == "__main__":
    main()
