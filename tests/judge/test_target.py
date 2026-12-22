"""CPU-only tests for Judge consumption of protected formal TARGET evidence.

The TARGET collector and bubblewrap executable are deterministic stubs.  A
real GPU is neither required nor exercised here; the tests establish the
binding and publication rules only.
"""

import hashlib
import json
import shutil
import time
from pathlib import Path

from judge.bindings import TARGET, judge_digest, load_run, snapshot_digest
from judge.model import CHECKS, FINAL, Request, Status
from judge.receipts import lock
from judge.service import accept, verify
from task import TaskError
from task.preflight import sha256_file
from task.schema import canonical
from tests.target_fixture import EXPECTED, TargetFixture


def tree_state(root: Path) -> dict[str, tuple[int, bytes]]:
    state = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        state[relative] = (path.stat().st_mode & 0o777,
                           b"" if path.is_dir() else path.read_bytes())
    return state


class TargetJudgeFixture(TargetFixture):
    """Publish TARGET evidence, then construct a protected Runtime around it."""

    def setUp(self):
        super().setUp()
        self.collector_marker = self.root / "collector-ran"
        self.evidence = self.prepare_target(self.collector_marker)
        self.collector_marker.unlink()
        self.target_record = json.loads((self.evidence / "target-record.json").read_text())
        self.candidate_id = self.target_record["candidate_id"]
        self.protected = self.root / "protected"
        self.protected.mkdir(mode=0o700)
        self.runtime = self.protected / "runs" / "run-1"
        self.runtime.mkdir(parents=True, mode=0o700)
        self.snapshot = self.runtime / "snapshots" / self.candidate_id
        shutil.copytree(self.candidate, self.snapshot)
        self.protect(self.snapshot)
        self.collector = self.runtime / "collector.py"
        shutil.copyfile(Path(self.target_record["collector"]["path"]), self.collector)
        self.collector.chmod(0o400)
        self.run_record = {
            "schema_version": "1",
            "task_id": self.task["task_id"],
            "run_id": "run-1",
            "mode": TARGET,
            "frozen": str(self.frozen),
            "freeze_digest": sha256_file(self.frozen / "freeze.json"),
            "judge_digest": judge_digest(),
            "workflow_digest": "0" * 64,
            "collector": {"sha256": sha256_file(self.collector), "timeout_seconds": 2},
            "expected": dict(EXPECTED),
            "current_candidate": {
                "candidate_id": self.candidate_id,
                "snapshot_digest": snapshot_digest(self.snapshot),
            },
            "target": {
                "path": str(self.evidence),
                "record_sha256": sha256_file(self.evidence / "target-record.json"),
                "candidate_id": self.candidate_id,
                "candidate_fingerprint": self.target_record["candidate_fingerprint"],
            },
            "attempts": {
                check: {"attempt_id": "first", "valid_until": int(time.time()) + 300}
                for check in (*CHECKS, FINAL)
            },
        }
        self.write_run()

    @staticmethod
    def protect(root: Path) -> None:
        for path in sorted(root.rglob("*"), reverse=True):
            path.chmod(0o500 if path.is_dir() else 0o400)
        root.chmod(0o700)

    def write_run(self) -> None:
        with lock(self.runtime / ".runtime.lock"):
            path = self.runtime / "run-next.json"
            path.write_bytes(canonical(self.run_record))
            path.chmod(0o400)
            path.replace(self.runtime / "run.json")

    def request(self, check: str = CHECKS[0]) -> Request:
        return Request(self.task["task_id"], "run-1", self.candidate_id, check)

    def load(self):
        return load_run(self.runtime, self.request())

    def verify_all(self):
        results = {check: verify(self.runtime, self.request(check)) for check in CHECKS}
        self.assertFalse(self.collector_marker.exists())
        return results


class TargetEvidenceTest(TargetJudgeFixture):

    def test_load_run_accepts_protected_target_evidence(self):
        run = self.load()
        self.assertEqual(run.mode, TARGET)
        self.assertEqual(run.target.candidate_fingerprint, self.target_record["candidate_fingerprint"])
        self.assertEqual(run.target.record_sha256,
                         sha256_file(self.evidence / "target-record.json"))
        run.target.verify(run.snapshot)

    def test_target_checks_pass_without_launching_a_collector(self):
        results = self.verify_all()
        for check, result in results.items():
            with self.subTest(check=check):
                self.assertEqual(result.status, Status.PASS, result.reason)
                self.assertFalse(result.formal_acceptance)
                receipt = json.loads(
                    (self.runtime / "receipts" / self.candidate_id / check / "first"
                     / "receipt.json").read_bytes())
                self.assertEqual(receipt["body"]["evidence_kind"], TARGET)
                self.assertFalse(receipt["body"]["formal_acceptance"])

    def test_acceptance_is_formal_only_after_target_checks(self):
        self.verify_all()
        final = accept(self.runtime, self.request(FINAL))
        self.assertEqual(final.status, Status.PASS, final.reason)
        self.assertTrue(final.formal_acceptance)
        receipt = json.loads(
            (self.runtime / "receipts" / self.candidate_id / FINAL / "first"
             / "receipt.json").read_bytes())
        self.assertEqual(receipt["body"]["evidence_kind"], TARGET)
        self.assertTrue(receipt["body"]["formal_acceptance"])
        self.assertEqual(final, accept(self.runtime, self.request(FINAL)))

    def test_tampered_artifact_is_rejected(self):
        run = self.load()
        artifact = self.evidence / "functional/run-001/functional.json"
        artifact.chmod(0o600)
        artifact.write_bytes(b"{}\n")
        with self.assertRaisesRegex(TaskError, "TARGET artifact digest changed"):
            run.target.verify(run.snapshot)

    def test_cannot_relabel_legacy_invocations_as_operator_launches(self):
        record = self.evidence / "target-record.json"
        self.target_record["sandbox"]["protocol"] = "launcher-v1"
        record.chmod(0o600)
        record.write_bytes(canonical(self.target_record))
        record.chmod(0o400)
        self.run_record["target"]["record_sha256"] = sha256_file(record)
        self.write_run()
        with self.assertRaisesRegex(TaskError, "launcher mismatch"):
            self.load()

    def test_load_run_rejects_tampered_artifact_bytes(self):
        artifact = self.evidence / "functional/run-001/functional.json"
        artifact.chmod(0o600)
        artifact.write_bytes(b"{}\n")
        with self.assertRaisesRegex(TaskError, "TARGET artifact digest changed"):
            self.load()

    def test_accept_rejects_tampered_artifact_after_check_receipts(self):
        self.verify_all()
        artifact = self.evidence / "functional/run-001/functional.json"
        artifact.chmod(0o600)
        artifact.write_bytes(b"{}\n")
        with self.assertRaisesRegex(TaskError, "TARGET artifact digest changed"):
            accept(self.runtime, self.request(FINAL))

    def test_tampered_record_digest_is_rejected(self):
        record = self.evidence / "target-record.json"
        record.chmod(0o600)
        record.write_bytes(b"{}\n")
        with self.assertRaisesRegex(TaskError, "TARGET record digest mismatch"):
            self.load()

    def test_tampered_run_binding_digest_is_rejected(self):
        self.run_record["target"]["record_sha256"] = hashlib.sha256(b"wrong").hexdigest()
        self.write_run()
        with self.assertRaisesRegex(TaskError, "TARGET record digest mismatch"):
            self.load()

    def test_tampered_candidate_is_rejected(self):
        recipe = self.snapshot / "recipe.json"
        recipe.chmod(0o600)
        recipe.write_bytes(canonical({"registry": "tampered"}))
        self.run_record["current_candidate"]["snapshot_digest"] = snapshot_digest(self.snapshot)
        self.write_run()
        with self.assertRaisesRegex(TaskError, "TARGET candidate fingerprint"):
            self.load()

    def test_unprotected_target_directory_is_rejected(self):
        self.evidence.chmod(0o777)
        with self.assertRaisesRegex(TaskError, "directory is not protected"):
            self.load()

    def test_target_evidence_is_not_rewritten_by_verify_or_accept(self):
        before_target = tree_state(self.evidence)
        before_snapshot = tree_state(self.snapshot)
        self.verify_all()
        self.assertTrue(accept(self.runtime, self.request(FINAL)).formal_acceptance)
        self.assertEqual(tree_state(self.evidence), before_target)
        self.assertEqual(tree_state(self.snapshot), before_snapshot)


class TargetObservationsTest(TargetJudgeFixture):
    def make_collector(self, marker=None):
        path = super().make_collector(marker)
        with path.open("a") as stream:
            stream.write("""
if args.check_id == "functional":
    (out / "functional.json").write_text(json.dumps({"status": "PASS"}))
if args.check_id == "data":
    (out / "samples.json").write_text(json.dumps(
        {rank: shard[::-1] for rank, shard in training["sample_ids_by_rank"].items()}))
if args.check_id == "numerics":
    training["seed"] += 1
    (out / "effective.json").write_text(json.dumps({"training": training, "assets": assets}))
""")
        return path

    def test_bound_observations_can_still_fail_the_checks(self):
        results = self.verify_all()
        self.assertEqual(results["functional"].status, Status.INCONCLUSIVE)
        self.assertEqual(results["data"].status, Status.FAIL)
        self.assertIn("order differ", results["data"].reason)
        self.assertEqual(results["numerics"].status, Status.INCONCLUSIVE)
        self.assertIn("effective training/assets differ", results["numerics"].reason)
        self.assertEqual(results["integrity"].status, Status.PASS)
        final = accept(self.runtime, self.request(FINAL))
        self.assertEqual(final.status, Status.FAIL)
        self.assertIsNone(final.receipt)
        self.assertFalse(final.formal_acceptance)
