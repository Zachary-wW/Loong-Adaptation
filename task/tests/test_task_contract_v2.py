"""Exercise v2 through the CLI and real, independent CPU collector runs."""

import hashlib
import json
from copy import deepcopy

from testing.cli_fixture import CliFixture, FIXTURE

from task.freeze import artifact_manifest
from task.schema import canonical, digest


METRICS = '''        value = COMPUTE
        record = {'step': step, 'rank': rank, 'metrics': {config['metric']: value}}
        records.append(record)
if mode == 'missing_step':
    records.pop()
if mode == 'duplicate_step':
    records.append(records[0])
if mode == 'wrong_rank':
    records[0]['rank'] = 9
if mode == 'flat':
    records[0] = {'step': args.start_step, 'rank': 0, 'loss': 1}
if mode == 'missing_metric':
    records[0]['metrics'].clear()
if mode == 'unknown_metric':
    records[0]['metrics']['unapproved'] = 1
if mode in ('bool', 'nan', 'overflow', 'huge_int'):
    records[0]['metrics'][config['metric']] = {
        'bool': True, 'nan': float('nan'), 'overflow': float('inf'), 'huge_int': 10**400,
    }[mode]
raw = ''.join(json.dumps(record) + '\\n' for record in records)
if mode == 'overflow':
    raw = raw.replace('Infinity', '1e400')
if mode == 'duplicate_metric':
    key = json.dumps(config['metric'])
    raw = raw.replace(key + ':', key + ': 0, ' + key + ':', 1)
(out / 'metrics.jsonl').write_text(raw)
'''


class VersionTwoTests(CliFixture):
    def setup_collector(self, *, second=False):
        metric, asset, name, count, target = (
            ("squared residual", "batch_manifest", "residual.py", 2, 1) if second else
            ("objective", "recipe", "objective.py", 1, 3)
        )
        self.entry = self.base / name
        compute = "(step + 1)**2 + int(out.name[-3:])" if second else "1 / (step + 1)"
        collector = FIXTURE.split("        value = float(step + 1)")[0]
        collector = collector.replace("import argparse", "import argparse\nimport hashlib").replace(
            "value['sha256'] for key, value in contract['assets'].items()",
            f"hashlib.sha256(Path(args.config).read_bytes()).hexdigest() for key in [{asset!r}]",
        )
        self.entry.write_text(collector + METRICS.replace("COMPUTE", compute))
        self.config.write_text(json.dumps({"mode": "ok", "metric": metric}))
        self.task.update(schema_version="2", model=name, assets={asset: self.task["assets"]["config"]},
                         metrics={metric: {"required": True, "semantics": "Observed after each update"},
                                  "diagnostic": {"required": False, "semantics": "Optional observation"}})
        self.task["base_launch"].update(entrypoint=str(self.entry))
        self.task["base_launch"]["args"][3] = "{" + asset + "}"
        del self.task["training"]["gradient_capture"], self.task["training"]["lr_capture"]
        self.task["comparison"] = {"base_repetitions": count, "target_repetitions": target,
                                   "rule": {"kind": "absolute_difference", "metric": metric,
                                            "atol": 0.0, "inclusive": not second}}
        self.save()
        return metric, asset, count

    def check_round_trip(self, *, second):
        metric, asset, count = self.setup_collector(second=second)
        preview = json.loads(self.cli("preflight").stdout)
        self.assertFalse(self.output.exists())
        self.assertIn("allow-fixture", self.cli("preflight", fixture=False, expected=2).stderr)
        self.assertFalse(json.loads(self.cli().stdout)["formal_acceptance"])

        def read(relative):
            return json.loads((self.output / relative).read_text())

        contract = read("task.yaml")
        frozen = read("freeze.json")
        summary = read("baseline/summary.json")
        for record in (contract, frozen, summary, read("staged-inputs.json")):
            self.assertEqual(record["schema_version"], "2")
        self.assertEqual(frozen["contract_digest"], preview["contract_digest"])
        self.assertEqual(contract["comparison"], self.task["comparison"])
        self.assertEqual(contract["metrics"], self.task["metrics"])
        self.assertEqual(summary["base_invocations"], count)
        self.assertEqual(summary["evidence_kind"], "local_fixture")
        self.assertFalse(summary["determinism_confirmed"])
        values = []
        for index in range(1, count + 1):
            attempt = f"baseline/run-{index:03d}"
            invocation = read(f"{attempt}/invocation.json")
            self.assertEqual(invocation["argv"][2], str(self.entry))
            self.assertEqual(invocation["argv"][6], str(self.config))
            self.assertEqual(invocation["side"], "BASE")
            self.assertEqual(invocation["evidence_kind"], "local_fixture")
            self.assertEqual(read(f"{attempt}/effective.json")["assets"],
                             {asset: hashlib.sha256(self.config.read_bytes()).hexdigest()})
            records = [json.loads(line) for line in (self.output / attempt / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(set(records[0]["metrics"]), {metric})
            values.append(records[0]["metrics"][metric])
        if second:
            self.assertNotEqual(values[0], values[1])
        self.cli("verify")

    def test_objective_round_trip(self):
        self.check_round_trip(second=False)

    def test_residual_round_trip_and_changed_asset(self):
        self.check_round_trip(second=True)
        self.config.write_text("changed asset outside the frozen directory")
        self.assertIn(f"immutable input changed: {self.config}", self.cli("verify", expected=2).stderr)

    def test_reject_invalid_collection(self):
        self.setup_collector()
        for mode, error in {
            "missing_step": "missing required steps/ranks", "duplicate_step": "unexpected or duplicate",
            "wrong_rank": "unexpected or duplicate", "flat": "step, rank, metrics",
            "missing_metric": "missing required or unknown", "unknown_metric": "missing required or unknown",
            "wrong_samples": "sample sequence", "wrong_effective": "effective configuration",
            "bool": "non-finite/invalid", "nan": "non-finite JSON", "overflow": "invalid BASE metrics.jsonl",
            "huge_int": "non-finite/invalid", "duplicate_metric": "duplicate JSON key",
        }.items():
            with self.subTest(mode=mode):
                self.mode_for_v2(mode)
                self.assert_blocked(error)

    def mode_for_v2(self, mode):
        config = json.loads(self.config.read_text())
        self.config.write_text(json.dumps({**config, "mode": mode}))

    def test_reject_invalid_schema(self):
        self.setup_collector()
        original = deepcopy(self.task)
        for keys, value, error in (
            (("schema_version",), 2, "unsupported schema_version"),
            (("metrics",), {}, "at least one required"),
            (("metrics", "objective", "semantics"), " ", "non-empty string"),
            (("metrics", "objective", "required"), 1, "must be a boolean"),
            (("comparison", "rule", "metric"), "diagnostic", "must name a required metric"),
            (("comparison", "rule", "atol"), 10**400, "must be finite"),
            (("comparison", "rule", "atol"), -1, "must be finite"),
            (("comparison", "rule", "inclusive"), 1, "must be a boolean"),
            (("comparison", "target_repetitions"), 0, "integer >= 1"),
            (("comparison", "base_repetitions"), 3, "budget.max_base_runs"),
            (("assets", "steps"), original["assets"]["recipe"], "collides with built-in"),
            (("training", "lr_capture"), "legacy", "unknown fields"),
            (("evidence_kind",), "official_base", "requires a positive GPU allocation"),
        ):
            with self.subTest(keys=keys, error=error):
                self.task = deepcopy(original)
                parent = self.task
                for key in keys[:-1]:
                    parent = parent[key]
                parent[keys[-1]] = value
                self.save()
                self.assert_blocked(error, "preflight")

    def test_reject_version_mismatch_even_with_updated_hashes(self):
        self.setup_collector()
        self.cli()
        frozen_path = self.output / "freeze.json"
        original = json.loads(frozen_path.read_text())
        for relative in ("task.yaml", "staged-inputs.json", "baseline/summary.json"):
            with self.subTest(artifact=relative):
                path = self.output / relative
                before = path.read_bytes()
                payload = dict(json.loads(before), schema_version="1")
                path.write_bytes(canonical(payload))
                frozen = dict(original, artifacts=artifact_manifest(self.output))
                if relative == "task.yaml":
                    frozen["contract_digest"] = digest(payload)
                if relative == "staged-inputs.json":
                    frozen["staged_inputs_digest"] = hashlib.sha256(path.read_bytes()).hexdigest()
                frozen_path.write_bytes(canonical(frozen))
                (self.output / "freeze.sha256").write_text(hashlib.sha256(frozen_path.read_bytes()).hexdigest())
                self.assertIn(f"frozen schema_version mismatch: {relative}", self.cli("verify", expected=2).stderr)
                path.write_bytes(before)

    def test_reject_changed_preparation_tool_digest(self):
        self.setup_collector()
        self.cli()
        frozen_path = self.output / "freeze.json"
        record = json.loads(frozen_path.read_text())
        record["tools"]["runner"]["schema.py"] = "0" * 64
        frozen_path.write_bytes(canonical(record))
        (self.output / "freeze.sha256").write_text(hashlib.sha256(frozen_path.read_bytes()).hexdigest())
        self.assertIn("preparation tool digest mismatch", self.cli("verify", expected=2).stderr)

    def test_asset_name_does_not_enable_attribute_lookup_in_arguments(self):
        self.setup_collector()
        self.task["assets"]["recipe.__class__"] = self.task["assets"]["recipe"]
        self.task["base_launch"]["args"][3] = "{recipe.__class__}"
        self.save()
        self.assert_blocked("unknown/unsafe BASE argument placeholder", "preflight")
