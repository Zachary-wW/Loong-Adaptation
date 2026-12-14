"""Reusable fixture for tests that drive the public Task CLI."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "scripts" / "run.sh"

FIXTURE = '''import argparse
import json
import os
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--output', required=True)
parser.add_argument('--config', required=True)
parser.add_argument('--seed', type=int, required=True)
parser.add_argument('--start-step', type=int, required=True)
parser.add_argument('--steps', type=int, required=True)
args = parser.parse_args()
out = Path(args.output)
config = json.loads(Path(args.config).read_text())
mode = config['mode']
if mode == 'fail':
    print('fixture deliberate failure', file=sys.stderr)
    raise SystemExit(7)
if mode == 'timeout':
    time.sleep(5)
if mode == 'slow':
    # Keep the lock-ownership test window larger than a competing CLI's
    # preflight under a loaded test runner.
    time.sleep(1.0)
if mode == 'mutate':
    with Path(__file__).open('a') as stream:
        stream.write('\\n# illegal fixture mutation\\n')
contract = json.loads(Path(os.environ['MODELADAPTER_CONTRACT']).read_text())
train = contract['training']
assert (args.seed, args.start_step, args.steps) == (train['seed'], train['start_step'], train['steps'])
effective = {'training': train, 'assets': {key: value['sha256'] for key, value in contract['assets'].items()}}
if mode == 'wrong_effective':
    effective['training']['seed'] += 1
if mode == 'wrong_typed_effective':
    effective['training']['optimizer']['config']['foreach'] = 1
(out / 'effective.json').write_text(json.dumps(effective))
samples = train['sample_ids_by_rank']
if mode == 'wrong_samples':
    samples['0'][0] = 'wrong'
(out / 'samples.json').write_text(json.dumps(samples))
records = []
for step in range(args.start_step, args.start_step + args.steps):
    for rank in range(train['world_size']):
        value = float(step + 1)
        if mode == 'unstable' and out.name != 'run-001':
            value += 1.0
        record = {'step': step, 'rank': rank, 'metrics': {'loss': value, 'grad_norm': 0.5}}
        records.append(record)
if mode == 'missing_step':
    records.pop()
if mode == 'duplicate_step':
    records.append(records[0])
if mode == 'missing_gradient':
    del records[0]['metrics']['grad_norm']
if mode == 'nan':
    records[0]['metrics']['loss'] = float('nan')
(out / 'metrics.jsonl').write_text(''.join(json.dumps(record) + '\\n' for record in records))
if mode == 'extra_artifact':
    (out / 'raw.txt').write_text('local fixture raw output')
if mode == 'remove_stdout':
    (out / 'stdout.log').unlink()
if mode == 'remove_stderr':
    (out / 'stderr.log').unlink()
print('local fixture completed')
'''


class CliFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="loong-adaptation-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.base = self.root / "base"
        self.base.mkdir()
        self.entry = self.base / "native.py"
        self.entry.write_text(FIXTURE)
        self.target = self.root / "target"
        self.target.mkdir()
        self.asset_root = self.root / "assets"
        self.asset_root.mkdir()
        for name in ("dataset", "checkpoint", "tokenizer", "manifest"):
            (self.asset_root / name).write_text(f"fixture {name}\n")
        self.config = self.asset_root / "config.json"
        self.config.write_text(json.dumps({"mode": "ok"}))
        self.task_path = self.root / "task.yaml"
        self.output = self.root / "runs" / "frozen"
        binding = lambda path: {"path": str(path), "version": "fixture-v1"}
        env = {"python": sys.executable, "python_version": ".".join(map(str, sys.version_info[:3])),
               "version": "fixture-environment-v1", "manifest": binding(self.asset_root / "manifest")}
        self.task = {
            "schema_version": "2", "task_id": "fixture-train", "model": "local-fixture",
            "scope": "train", "evidence_kind": "local_fixture",
            "base_paths": [binding(self.base)], "transplant_path": str(self.target),
            "landing_dir": "model", "write_paths": ["model", "WORK_LOG.md"],
            "base_env": copy.deepcopy(env), "target_env": copy.deepcopy(env),
            "assets": {key: binding(self.asset_root / ("config.json" if key == "config" else key))
                       for key in ("dataset", "checkpoint", "tokenizer", "config")},
            "base_launch": {"entrypoint": str(self.entry), "cwd": str(self.base),
                "args": ["--output", "{output_dir}", "--config", "{config}", "--seed", "{seed}",
                         "--start-step", "{start_step}", "--steps", "{steps}"],
                "env": {}, "timeout_seconds": 2, "artifacts": []},
            "target_launch": {"status": "pending_candidate", "framework": "fixture-framework",
                "entrypoint_constraint": "Native framework inside a fixed candidate", "bind_before": "formal_acceptance"},
            "training": {"seed": 42, "precision": "fp32", "micro_batch_size": 1, "world_size": 1,
                "gradient_accumulation_steps": 1, "optimizer": {"name": "fixture-SGD", "config": {"lr": 0.001}},
                "scheduler": {"name": "fixture-constant", "config": {}}, "step_unit": "global_optimizer_step",
                "start_step": 2, "steps": 2, "sample_ids_by_rank": {"0": ["sample-a", "sample-b"]}},
            "metrics": {"loss": {"required": True, "semantics": "Fixture objective"},
                        "grad_norm": {"required": True, "semantics": "Gradient norm"}},
            "comparison": {"base_repetitions": 2, "target_repetitions": 1,
                           "rule": {"kind": "absolute_difference", "metric": "loss",
                                    "atol": 0, "inclusive": True}},
            "budget": {"gpus": 0, "max_base_runs": 2, "max_gpu_hours": 0,
                       "max_wall_seconds": 5, "max_repair_rounds": 1}}
        self.save()

    def save(self):
        self.task_path.write_text(yaml.safe_dump(self.task))

    def mode(self, mode):
        self.config.write_text(json.dumps({"mode": mode}))

    def command(self, command="prepare", *, fixture=True, output=None):
        args = [str(RUN), command]
        if command == "verify":
            args += ["--frozen", str(output or self.output)]
        else:
            args += ["--task", str(self.task_path), "--output", str(output or self.output)]
            if fixture:
                args.append("--allow-fixture")
        return args

    def cli(self, command="prepare", *, expected=0, fixture=True, output=None, env=None):
        result = subprocess.run(self.command(command, fixture=fixture, output=output), cwd=self.root,
                                capture_output=True, text=True, timeout=15,
                                env={**os.environ, **env} if env else None)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def assert_blocked(self, expected_text, command="prepare"):
        result = self.cli(command, expected=2)
        self.assertIn(expected_text, result.stderr)
        self.assertFalse(self.output.exists())
