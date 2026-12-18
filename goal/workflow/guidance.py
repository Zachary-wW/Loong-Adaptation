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
    "place_model": "Move model definitions to the authorized model package and update imports.",
    "place_data": "Keep datasets and samplers in an authorized data package. Stop if none is authorized.",
    "restrict_config": "Keep only configuration and documentation in the config package.",
    "restrict_registration": "Restore existing registry entries and keep only registration for the frozen key.",
    "isolate_shared": "Restore shared classes and move model-specific branching into the authorized package.",
}
PLACEMENT = {
    "misplaced_model": "place_model", "missing_model": "place_model",
    "misplaced_data": "place_data", "config_file": "restrict_config",
    "registration_scope": "restrict_registration", "shared_logic": "isolate_shared",
}
ADAPTATION = (*FUNCTIONAL_FIELDS, *DATA_FIELDS, "sample_order")
SIGNALS = (*ADAPTATION, "loss_drift", *PLACEMENT)
PRECISION = {"forward", "update"}


def allowed_action(signal, action):
    if not isinstance(action, str) or action not in HINTS:
        return False
    if signal in PLACEMENT:
        return PLACEMENT[signal] == action
    return (signal in SIGNALS and action not in PLACEMENT.values()
            and (action in PRECISION) == (signal == "loss_drift"))


def validate_policy(policy):
    fields(policy, "rsi_policy", ("version", "rules"))
    require(policy["version"] == "1" and isinstance(policy["rules"], dict), "invalid RSI policy")
    for signal, action in policy["rules"].items():
        require(allowed_action(signal, action), "invalid RSI diagnostic rule")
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
    return _event(binding, symptoms, {key: ref.body_sha256 for key, ref in receipts.items()})


def placement_event(binding, evidence, diagnostic):
    signal = diagnostic["signal"]
    require(signal in PLACEMENT and diagnostic["status"] == "FAIL", "invalid placement diagnostic")
    return _event(binding, [signal], {"kind": "placement", "run": binding["run_id"], "evidence": evidence,
                                      "plan": binding["placement_digest"], "diagnostic": diagnostic})


def _event(binding, symptoms, identity):
    policy = binding["rsi_policy"]
    return {
        "source": binding["evidence_kind"],
        "group": digest(binding["task_id"]),
        "id": digest(identity),
        "signals": symptoms,
        "policy_digest": digest(policy),
        "suggestion": suggest(policy, symptoms),
        "formal_acceptance": False,
    }
