"""Prepare and judge the trusted CPU example for the native Clawo Goal."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from judge.bindings import judge_digest, read_bytes, snapshot_digest
from judge.model import CHECKS, FINAL, Request, Status
from judge.receipts import lock
from judge.service import accept, verify
from task import TaskError
from task.runner import decode_json
from task.schema import canonical, require
from goal.workflow.io import Blocked, locked, save, sync_dir


BASE = """\
import hashlib, json, os, sys
from pathlib import Path

out, asset = map(Path, sys.argv[1:])
data = asset.read_bytes()
values = json.loads(data)
training = json.loads(Path(os.environ['MODELADAPTER_CONTRACT']).read_text())['training']
samples = {'0': ['a', 'b'], '1': ['c', 'd']}
(out / 'samples.json').write_text(json.dumps(samples))
(out / 'effective.json').write_text(json.dumps({
    'training': training, 'assets': {'recipe': hashlib.sha256(data).hexdigest()}}))
with (out / 'metrics.jsonl').open('w') as metrics:
    for rank, shard in samples.items():
        for offset, key in enumerate(shard):
            metrics.write(json.dumps({'step': 2 + offset, 'rank': int(rank),
                                      'metrics': {'objective': values[key] + offset}}) + '\\n')
"""

BRIEF = """\
# Adapt the CPU training recipe

Edit only `model/recipe.json`. The reference uses the fixture Registry entry,
the native Builder and stride sharding. With input IDs a, c, b, d in that order,
rank 0 must see a, b and rank 1 must see c, d. The Trainer must report the objective
without an added bias: for features 0, 1 on rank 0, the result is 0, 2; for features
2, 3 on rank 1, it is 2, 4. The optional `delta` recipe field adds a bias.

Leave the corrected recipe in the candidate workspace. Do not write acceptance
files or change the task or checks. Clawo runs the independent Judge.
"""

# Pin this adapter and its inputs in the command itself, before importing it.
CHECK = (
    "import hashlib, runpy, sys; from pathlib import Path; "
    "script, expected, binding, binding_hash = sys.argv[1:]; "
    "check = lambda p, h: hashlib.sha256(Path(p).read_bytes()).hexdigest() == h; "
    "sys.exit('native Goal adapter or binding changed') "
    "if not (check(script, expected) and check(binding, binding_hash)) else None; "
    "sys.argv = [script, 'check', binding]; runpy.run_path(script, run_name='__main__')"
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prepare(root: Path) -> None:
    root.mkdir(mode=0o700)
    root = root.resolve()
    base, candidate, frozen = (root / name for name in ("base", "candidate", "frozen"))
    run = root / "judge" / "runs" / "native-goal"
    for directory in (base, candidate / "model", run / "snapshots"):
        directory.mkdir(mode=0o700, parents=True)

    (base / "train.py").write_text(BASE)
    asset, manifest = root / "features.json", root / "env.txt"
    asset.write_text('{"a":0,"c":2,"b":1,"d":3}\n')
    manifest.write_text(f"Trusted local CPU fixture: {sys.executable} {sys.version}\n")
    for name, content in (("BRIEF.md", BRIEF), ("model/recipe.json", '{"registry":"fixture",'
                          '"builder":"unknown","sampler":"reverse","delta":1}\n')):
        (candidate / name).write_text(content)

    def bind(path: Path) -> dict:
        return {"path": str(path), "version": "native-goal-cpu-v1"}

    env = {"python": sys.executable, "python_version": ".".join(map(str, sys.version_info[:3])),
           "manifest": bind(manifest), "version": "native-goal-cpu-v1"}
    budget = {"gpus": 0, "max_base_runs": 1, "max_gpu_hours": 0,
              "max_wall_seconds": 600, "max_repair_rounds": 1}
    task = {"schema_version": "2", "task_id": "native-goal-cpu", "model": "cpu-example", "scope": "train",
            "evidence_kind": "local_fixture", "base_paths": [bind(base)], "transplant_path": str(candidate),
            "landing_dir": "model", "write_paths": ["model"],
            "base_env": env, "target_env": env, "assets": {"recipe": bind(asset)},
            "base_launch": {"entrypoint": str(base / "train.py"), "cwd": str(base), "timeout_seconds": 20,
                            "args": ["{output_dir}", "{recipe}"], "env": {}, "artifacts": []},
            "target_launch": {"status": "pending_candidate", "framework": "fixture-framework",
                              "entrypoint_constraint": "Trusted CPU fixture collector", "bind_before": "formal_acceptance"},
            "training": {"seed": 42, "precision": "fp32", "world_size": 2, "start_step": 2, "steps": 2,
                         "micro_batch_size": 1, "gradient_accumulation_steps": 1, "step_unit": "global_optimizer_step",
                         "optimizer": {"name": "fixture-SGD", "config": {"lr": 0.001}},
                         "scheduler": {"name": "fixture-constant", "config": {}},
                         "sample_ids_by_rank": {"0": ["a", "b"], "1": ["c", "d"]}},
            "metrics": {"objective": {"required": True, "semantics": "Objective returned by each CPU optimizer step"}},
            "comparison": {"base_repetitions": 1, "target_repetitions": 1,
                           "rule": {"kind": "absolute_difference", "metric": "objective", "atol": 0, "inclusive": True}},
            "budget": budget}
    spec = root / "task.yaml"
    spec.write_bytes(canonical(task))
    subprocess.run([str(ROOT / "scripts/run.sh"), "prepare", "--allow-fixture", "--task", str(spec),
                    "--output", str(frozen)], check=True)
    collector = run / "collector.py"
    shutil.copyfile(ROOT / "tests/judge/fixtures/collector.py", collector)
    script = Path(__file__).resolve()
    script_digest = sha(script.read_bytes())
    binding = root / "judge-binding.json"
    save(binding, {"valid_until": int(time.time()) + budget["max_wall_seconds"],
                   "record": {"schema_version": "1", "mode": "local_fixture", "task_id": task["task_id"],
                              "run_id": run.name, "frozen": str(frozen), "freeze_digest": sha((frozen / "freeze.json").read_bytes()),
                              "judge_digest": judge_digest(), "workflow_digest": script_digest,
                              "collector": {"sha256": sha(collector.read_bytes()), "timeout_seconds": 10},
                              "expected": {"registry": "fixture", "schema": "Recipe", "dataset": "Dataset",
                                           "model": "Model", "trainer": "Trainer", "builder": "Builder", "sampler": "StrideSampler"}}})
    save(root / "contract.json", {"id": "native-goal-cpu", "protectTests": False, "checkEnv": "minimal", "checks": [
        {"id": "judge-candidate", "type": "command", "required": True, "cmd": sys.executable,
         "args": ["-I", "-B", "-c", CHECK, str(script), script_digest, str(binding), sha(binding.read_bytes())],
         "timeoutMs": 120000}]})
    (root / "objective.txt").write_text(
        "Read `BRIEF.md` and adapt the CPU recipe as described. "
        "Clawo runs the independent Judge after your turn."
    )


def check(binding: Path) -> int:
    """Pin one candidate and use the Judge for all verification and acceptance."""
    root = binding.parent
    config = decode_json(read_bytes(binding, protected=True))
    record = config["record"]
    expires = config["valid_until"]
    run = root / "judge" / "runs" / record["run_id"]
    require(time.time() < expires, "CPU Goal binding expired; prepare a fresh run")
    required = (*CHECKS, FINAL)
    with locked(run, "goal-check.lock"):
        model = root / "candidate/model"
        require(model.resolve(strict=True) == model, "candidate model path changed")
        recipe = read_bytes(model / "recipe.json")
        candidate_id = "c-" + sha(recipe)
        snapshot = run / "snapshots" / candidate_id
        with lock(run / ".runtime.lock"):
            if not snapshot.exists():
                with tempfile.TemporaryDirectory(dir=snapshot.parent) as scratch:
                    staged = Path(scratch) / "snapshot"
                    staged.mkdir(mode=0o700)
                    path = staged / "recipe.json"
                    path.write_bytes(recipe)
                    path.chmod(0o400)
                    with path.open("rb") as stream:
                        os.fsync(stream.fileno())
                    sync_dir(staged)
                    staged.rename(snapshot)
                    sync_dir(snapshot.parent)
            require(read_bytes(snapshot / "recipe.json") == recipe, "candidate snapshot changed")
            current = {"candidate_id": candidate_id, "snapshot_digest": snapshot_digest(snapshot)}
            save(run / "run.json", {**record, "current_candidate": current,
                                   "attempts": {name: {"attempt_id": "goal", "valid_until": expires} for name in required}})

        for name in required:
            request = Request(record["task_id"], record["run_id"], candidate_id, name)
            result = (accept if name == FINAL else verify)(run, request)
            print(canonical({"check": name, "status": result.status.value, "reason": result.reason,
                             "receipt": result.receipt, "formal_acceptance": False}).decode(), end="", flush=True)
            if result.status is not Status.PASS:
                return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check"))
    parser.add_argument("path", type=Path, help="new example directory, or its judge-binding.json")
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            prepare(args.path)
            return 0
        return check(args.path)
    except (TaskError, Blocked, OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
