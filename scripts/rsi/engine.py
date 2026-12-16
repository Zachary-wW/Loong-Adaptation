"""Fit a small diagnostic policy on reviewed examples, then gate once on held-out tasks."""

from goal.workflow.guidance import HINTS, PRECISION, SIGNALS, suggest, validate_policy
from judge.model import sha256
from task.schema import digest, fields, require

SPLITS = ("train", "holdout")
EMPTY = {"version": "1", "rules": {}}


def validate_case(row):
    fields(row, "case", ("event", "split", "action"))
    sample = row["event"]
    fields(sample, "event", ("source", "group", "id", "signals", "suggestion", "policy_digest", "formal_acceptance"))
    require(row["split"] in SPLITS, "invalid case split")
    require(sample["source"] in ("local_fixture", "official_target", "synthetic")
            and sample["formal_acceptance"] is False, "invalid diagnostic event")
    for key in ("id", "group", "policy_digest"):
        sha256(sample[key], key)
    keys = sample["signals"]
    require(isinstance(keys, list) and keys and keys == [s for s in SIGNALS if s in keys]
            and ("loss_drift" not in keys or len(keys) == 1), "invalid diagnostic signals")
    for action in (row["action"], sample["suggestion"]):
        if action is not None:
            require(isinstance(action, str) and action in HINTS
                    and (action in PRECISION) == ("loss_drift" in keys), "invalid diagnostic action")
    return row


def validate_cases(rows):
    require(isinstance(rows, list) and 1 <= len(rows) <= 10000, "expected 1..10000 reviewed cases")
    groups, seen = {}, set()
    for row in rows:
        sample = validate_case(row)["event"]
        require(sample["id"] not in seen, "duplicate diagnostic event")
        seen.add(sample["id"])
        require(groups.setdefault(sample["group"], row["split"]) == row["split"],
                "same task group appears in both splits")
    require(set(groups.values()) == set(SPLITS), "train and holdout task groups are both required")
    require(len({row["event"]["source"] for row in rows}) == 1, "do not pool different evidence sources")


def predict(policy, row):
    return suggest(policy, row["event"]["signals"])


def score(action, row):
    # Abstention is better than pointing a repair at the wrong subsystem.
    if action == row["action"]:
        return 1
    return 0 if action is None else -1


def fit(train, baseline, rounds):
    """Try one rule change per round. Never select mutations on holdout."""
    policy, history = baseline, []
    for _ in range(rounds):
        before = [score(predict(policy, row), row) for row in train]
        best, gain = None, 0
        for signal in SIGNALS:
            actions = {r["action"] for r in train if signal in r["event"]["signals"]}
            for action in sorted(actions, key=lambda a: a or ""):
                rules = policy["rules"].copy()
                if action is None:
                    rules.pop(signal, None)
                else:
                    rules[signal] = action
                proposal = {"version": "1", "rules": rules}
                after = [score(predict(proposal, r), r) for r in train]
                if any(a < b for a, b in zip(after, before)):
                    continue
                if sum(after) - sum(before) > gain:
                    gain = sum(after) - sum(before)
                    best = (proposal, signal, action)
        if best is None:
            break
        policy, signal, action = best
        history.append({"signal": signal, "action": action, "train_gain": gain, "digest": digest(policy)})
    return policy, history


def compare(rows, baseline, candidate):
    results = []
    for row in rows:
        before, after = predict(baseline, row), predict(candidate, row)
        results.append({"id": row["event"]["id"], "signals": row["event"]["signals"],
                        "split": row["split"], "expected": row["action"], "before": before, "after": after,
                        "change": score(after, row) - score(before, row)})
    summary = {}
    for split in SPLITS:
        subset = [r for r in results if r["split"] == split]
        summary[split] = {
            "total": len(subset),
            "baseline_correct": sum(r["before"] == r["expected"] for r in subset),
            "candidate_correct": sum(r["after"] == r["expected"] for r in subset),
            "baseline_abstained": sum(r["before"] is None for r in subset),
            "candidate_abstained": sum(r["after"] is None for r in subset),
        }
    changed = {s for s in SIGNALS if baseline["rules"].get(s) != candidate["rules"].get(s)}
    # An unrelated win must not carry a new, untested rule into the next version.
    covered = {}
    for split in SPLITS:
        covered[split] = set()
        for r in results:
            if r["split"] == split and r["change"] > 0:
                for policy in (baseline, candidate):
                    first = next((s for s in r["signals"] if s in policy["rules"]), None)
                    if first:
                        covered[split].add(first)
    if any(r["change"] < 0 for r in results):
        reason = "regression"
    elif any(s["candidate_correct"] <= s["baseline_correct"] for s in summary.values()):
        reason = "no_strict_gain"
    elif any(not changed <= covered[split] for split in SPLITS):
        reason = "untested_change"
    else:
        reason = "improved"
    return results, summary, reason


def evaluate(rows, baseline, rounds, proposed=None):
    validate_cases(rows)
    validate_policy(baseline)
    require(type(rounds) is int and 1 <= rounds <= 32, "rounds must be between 1 and 32")
    if proposed is None:
        candidate, history = fit([r for r in rows if r["split"] == "train"], baseline, rounds)
    else:
        candidate, history = validate_policy(proposed), []
    results, summary, reason = compare(rows, baseline, candidate)
    keep = reason == "improved"
    selected = candidate if keep else baseline
    report = {
        "version": "1", "formal_acceptance": False, "source": rows[0]["event"]["source"],
        "decision": "KEEP" if keep else "RETAIN_BASELINE", "reason": reason,
        "cases_digest": digest(rows), "baseline_digest": digest(baseline), "candidate_digest": digest(candidate),
        "selected_digest": digest(selected), "mode": "fit" if proposed is None else "compare",
        "round_limit": rounds, "history": history, "summary": summary, "results": results,
    }
    return report, candidate, selected
