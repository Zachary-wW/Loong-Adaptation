"""Read archived repair references offline. No receipt is renewed or published."""

from pathlib import Path
from types import SimpleNamespace

from goal.workflow.guidance import event, validate_policy
from judge.model import CHECKS, FINAL, Status, identifier
from task.schema import digest, require

from .engine import EMPTY


def harvest(directory, load, *, pairs=None):
    root = directory.resolve(strict=True)
    binding = load(root / "binding.json")
    state = load(root / "attempts.json")
    run = load(root / "run.json")
    require("workspace_baseline" in binding and not state["invalid"], "expected clean managed run")
    require(binding["run_id"] == run["run_id"] and binding["task_id"] == run["task_id"]
            and binding["evidence_kind"] == run["mode"] and binding["workflow_digest"] == run["workflow_digest"],
            "run binding mismatch")
    binding["rsi_policy"] = validate_policy(binding.get("rsi_policy", EMPTY))

    def receipt(check, ref):
        path = Path(ref["path"])
        require(not path.is_absolute() and len(path.parts) == 5 and path.parts[0] == "receipts"
                and path.parts[2] == check and path.name == "receipt.json"
                and (root / path).resolve(strict=True) == root / path, "invalid receipt path")
        envelope = load(root / path)
        body = envelope["body"]
        require(digest(body) == envelope["body_sha256"] == ref["body_sha256"], "receipt digest mismatch")
        require(body["check_id"] == check and body["candidate_id"] == path.parts[1]
                and body["attempt_id"] == path.parts[3] and body["evidence_kind"] == run["mode"]
                and all(body[key] == run[key] for key in ("task_id", "run_id", "judge_digest", "freeze_digest")),
                "receipt identity mismatch")
        return body

    candidate = identifier(run["current_candidate"]["candidate_id"], "candidate")
    attempt = identifier(run["attempts"][FINAL]["attempt_id"], "attempt")
    final_path = f"receipts/{candidate}/{FINAL}/{attempt}/receipt.json"
    finals = [calls[FINAL] for calls in state["calls"].values()
              if FINAL in calls and calls[FINAL]["path"] == final_path]
    require(len(finals) == 1, "missing or ambiguous final receipt")
    final = receipt(FINAL, finals[0])
    require(final["status"] == "PASS" and set(final["checks"]) == set(CHECKS), "expected complete final PASS")
    for check, ref in final["checks"].items():
        body = receipt(check, ref)
        require(body["status"] == ref["status"] == "PASS" and body["candidate_id"] == candidate
                and body["candidate_digest"] == final["candidate_digest"]
                and body["run_binding_digest"] == final["run_binding_digest"]
                and body["attempt_id"] == ref["attempt_id"] == run["attempts"][check]["attempt_id"],
                "final receipt association mismatch")

    events = {}
    for evidence, route in state["actions"].items():
        refs = state["links"][evidence]
        require(refs == state["calls"][evidence] and set(refs) in (set(CHECKS), set(CHECKS) - {"numerics"}),
                "incomplete repair gate")
        bodies = {key: receipt(key, ref) for key, ref in refs.items()}
        identities = {(b["candidate_id"], b["candidate_digest"], b["run_binding_digest"]) for b in bodies.values()}
        require(len(identities) == 1 and next(iter(identities))[0] != candidate, "invalid repair candidate")
        checks = {key: SimpleNamespace(status=Status(b["status"]), reason=b["reason"],
                                       body_sha256=refs[key]["body_sha256"]) for key, b in bodies.items()}
        sample = event(binding, checks)
        if sample is None:
            continue
        expected = "repair-precision" if sample["signals"] == ["loss_drift"] else "repair-adaptation"
        require(route == expected and sample["id"] not in events, "conflicting repair references")
        if pairs is not None:
            pairs[sample["id"]] = (next(iter(identities))[0], candidate)
        events[sample["id"]] = sample
    return list(events.values()), finals[0]["body_sha256"]
