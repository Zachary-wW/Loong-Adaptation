"""Optional first diagnostic for an already authorized repair. Never routes a Gate."""

from judge.bindings import DATA_FIELDS, FUNCTIONAL_FIELDS
from judge.model import Status
from task.schema import digest, fields, require

# Policies select reviewed instructions by ID. Never interpolate a log, a
# historical prompt or a user-supplied command into the current Goal.
HINTS = {
    "registration": "Trace the selected registry key, typed schema and imported class back to the candidate checkout.",
    "dataset": "Inspect the dataset factory and the concrete dataset instantiated by the active configuration.",
    "builder": "Trace the actual data builder dispatch and check whether the active configuration selects a fallback.",
    "sampler": "Compare sampler construction, seed, epoch and rank partitioning with the frozen sample plan.",
    "sample_order": "Locate the first differing sample ID per rank before comparing transforms and batch collation.",
    "trainer": "Inspect the instantiated trainer and its model interface, optimizer and scheduler wiring.",
    "forward": "With identical inputs and RNG, compare intermediate forward tensors and loss masks at the first divergence.",
    "update": "Compare gradients, accumulation boundaries, optimizer updates and learning rate after the first equal forward.",
}
ADAPTATION = (*FUNCTIONAL_FIELDS, *DATA_FIELDS, "sample_order")
SIGNALS = (*ADAPTATION, "loss_drift")
PRECISION = {"forward", "update"}


def validate_policy(policy):
    fields(policy, "rsi_policy", ("version", "rules"))
    require(policy["version"] == "1" and isinstance(policy["rules"], dict), "invalid RSI policy")
    for signal, action in policy["rules"].items():
        require(signal in SIGNALS and isinstance(action, str) and action in HINTS
                and (action in PRECISION) == (signal == "loss_drift"), "invalid RSI diagnostic rule")
    return policy


def signals(checks):
    """Only recognize the current Judge's closed set of repair diagnostics."""
    found = set()
    for check, verdict in checks.items():
        if verdict.status == Status.PASS:
            continue
        if verdict.status != Status.FAIL:
            return []
        reason = verdict.reason
        if check == "numerics" and reason == "declared rule failed":
            found.add("loss_drift")
        elif check == "data" and reason == "observed sample IDs, rank shards, or order differ from the frozen plan":
            found.add("sample_order")
        elif check in ("functional", "data") and reason.startswith("unexpected observed "):
            names = reason.removeprefix("unexpected observed ").split(", ")
            if not set(names) <= set(FUNCTIONAL_FIELDS if check == "functional" else DATA_FIELDS):
                return []
            found.update(names)
        else:
            return []
    # A simultaneous structural failure takes precedence over numeric drift.
    return [key for key in ADAPTATION if key in found] or (["loss_drift"] if found else [])


def suggest(policy, symptoms):
    return next((policy["rules"][key] for key in SIGNALS if key in symptoms and key in policy["rules"]), None)


def event(binding, receipts):
    symptoms = signals(receipts)
    if not symptoms:
        return None
    policy = binding["rsi_policy"]
    return {
        "source": binding["evidence_kind"],
        "group": digest(binding["task_id"]),
        "id": digest({key: ref.body_sha256 for key, ref in receipts.items()}),
        "signals": symptoms,
        "policy_digest": digest(policy),
        "suggestion": suggest(policy, symptoms),
        "formal_acceptance": False,
    }
