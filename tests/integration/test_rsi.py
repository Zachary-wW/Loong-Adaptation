"""No agent, GPU, scheduler, external package or training data required."""

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path

from goal.workflow.guidance import event, signals, suggest, validate_policy
from judge.receipts import Receipt
from judge.model import Status, Verdict
from scripts.rsi.__main__ import main
from scripts.rsi.demo import examples
from scripts.rsi.engine import EMPTY, evaluate
from task import TaskError
from task.schema import canonical, digest


class PolicyTests(unittest.TestCase):
    def test_replay_learns_from_train_and_stops_at_plateau(self):
        cases = examples()
        report, proposed, selected = evaluate(cases, EMPTY, 8)
        self.assertEqual(report["decision"], "KEEP")
        self.assertFalse(report["formal_acceptance"])
        self.assertEqual(len(report["history"]), 5)
        self.assertEqual(report["summary"]["holdout"], {
            "total": 6, "baseline_correct": 0, "candidate_correct": 5,
            "baseline_abstained": 6, "candidate_abstained": 1})
        self.assertIsNone(suggest(selected, ["trainer"]))
        self.assertEqual(proposed, selected)
        self.assertEqual(evaluate(cases[::-1], EMPTY, 8)[1], proposed)
        self.assertEqual(evaluate(cases, selected, 8)[0]["reason"], "no_strict_gain")
        self.assertEqual(len(evaluate(cases, EMPTY, 1)[0]["history"]), 1)

    def test_unseen_holdout_does_not_influence_fit_and_can_veto_net_gain(self):
        cases = examples()
        expected = evaluate(cases, EMPTY, 8)[1]
        cases[-2]["action"] = "update"
        report, proposal, selected = evaluate(cases, EMPTY, 8)
        self.assertEqual(proposal, expected)
        self.assertEqual(report["reason"], "regression")
        self.assertGreater(report["summary"]["holdout"]["candidate_correct"], 0)
        self.assertEqual(selected, EMPTY)

    def test_no_uncovered_rules_or_hidden_edits(self):
        cases = examples()
        proposal = evaluate(cases, EMPTY, 8)[1]
        proposal["rules"]["dataset"] = "dataset"
        report, _, selected = evaluate(cases, EMPTY, 8, proposal)
        self.assertEqual(report["reason"], "untested_change")
        self.assertEqual(selected, EMPTY)
        for policy in ({"version": "1", "rules": {"builder": "run command"}},
                       {"version": "1", "rules": {"loss_drift": "builder"}},
                       {"version": "1", "rules": {}, "budget": 30},
                       {"version": "1", "rules": {"integrity": "sampler"}}):
            with self.assertRaises(TaskError):
                validate_policy(policy)

    def test_no_pooling_or_group_leakage(self):
        rows = examples()
        for key, value in [("group", rows[0]["event"]["group"]), ("id", rows[0]["event"]["id"]),
                           ("formal_acceptance", True), ("source", "official_target"),
                           ("signals", ["registry", "loss_drift"]), ("signals", ["shell"])]:
            invalid = deepcopy(rows)
            invalid[-1]["event"][key] = value
            with self.subTest(key=key), self.assertRaises(TaskError):
                evaluate(invalid, EMPTY, 8)
        with self.assertRaises(TaskError):
            evaluate(rows[:2], EMPTY, 8)
        for rounds in (0, True, 33):
            with self.assertRaises(TaskError):
                evaluate(rows, EMPTY, rounds)

    def test_collection_with_empty_policy_cannot_suggest_or_leak_paths(self):
        binding = {"rsi_policy": EMPTY, "task_id": "task-local", "evidence_kind": "local_fixture"}
        check = Receipt(Path("/private/raw"), "a" * 64, Status.FAIL, "declared rule failed", "a", False)
        sample = event(binding, {"numerics": check})
        self.assertIsNone(sample["suggestion"])
        self.assertNotIn("/private/raw", str(sample))
        self.assertNotIn("task-local", str(sample))
        self.assertEqual(sample["signals"], ["loss_drift"])
        self.assertIsNone(event(binding, {}))
        self.assertEqual(event(binding, {"numerics": check}), sample)

    def test_unknown_and_blocked_failures_cannot_generate_suggestions(self):
        failure = Verdict(Status.FAIL, "unexpected observed sampler")
        self.assertEqual(signals({"data": failure}), ["sampler"])
        for status in (Status.ERROR, Status.INCONCLUSIVE, Status.NOT_RUN, Status.FAIL):
            self.assertEqual(signals({"data": failure, "integrity": Verdict(status, "error")}), [])
        self.assertEqual(signals({"data": Verdict(Status.FAIL, "untrusted text")}), [])
        self.assertEqual(signals({"data": Verdict(Status.PASS, "unexpected observed sampler")}), [])
        self.assertEqual(signals({}), [])


class CliTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def cli(self, *args, code=0):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(main(list(map(str, args))), code, err.getvalue())
        return json.loads(out.getvalue()) if code == 0 else err.getvalue()

    def test_end_to_end_fixed_proposal_rejection_and_replay(self):
        first = self.root / "first"
        self.cli("demo", "--output", first)
        self.cli("demo", "--output", first, code=2)
        initial = first / "selected.json"
        bad = self.root / "bad.json"
        bad.write_bytes(canonical(EMPTY))
        second = self.root / "second"
        result = self.cli("run", "--cases", first / "cases.json", "--baseline", initial,
                          "--candidate", bad, "--output", second)
        self.assertEqual(result["decision"], "RETAIN_BASELINE")
        self.assertEqual(initial.read_bytes(), (second / "selected.json").read_bytes())
        self.assertEqual(self.cli("verify", second), result)
        (second / "selected.json").write_bytes(canonical(EMPTY))
        self.assertIn("replay mismatch", self.cli("verify", second, code=2))

    def test_review_individual_events_and_replay(self):
        source = self.root / "event.json"
        cases = self.root / "cases"
        for row in examples():
            source.write_bytes(canonical(row["event"]))
            self.cli("review", "--event", source, "--action", row["action"], "--split", row["split"],
                     "--output", cases)
        self.cli("review", "--event", source, "--action", "abstain", "--split", "train", "--output", cases, code=2)
        out = self.root / "run"
        result = self.cli("run", "--cases", cases, "--output", out)
        self.assertEqual(result, self.cli("verify", out))
        self.assertEqual(result["selected_digest"], digest(evaluate(examples(), EMPTY, 8)[2]))
        (out / "report.md").write_text("changed")
        self.cli("verify", out, code=2)
