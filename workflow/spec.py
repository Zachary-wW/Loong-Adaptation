"""Compile the frozen training stages to Clawo 8.6.0 nodes."""

CLAWO_VERSION = "8.6.0"
CLAWO_INTEGRITY = "sha512-kNgJHVR5t/2BYMa9Vhsj3cjy9z9IgNuniaJILB0fYQEYNoPyV3nYG22/KXfiHi5CAANFkwpMQBCOVVVf//ClVQ=="
STAGES = ("adaptation", "precision")
SKILLS = {"adaptation": "model-adaptation", "precision": "precision-alignment"}
FINAL = "final_contract"


def gate_checks(binding):
    checks = binding["checks"]
    return {"adaptation-gate": [c for c in checks if c != "numerics"], "precision-gate": checks}


def compile_spec(binding):
    root, run = binding["root"], binding["run_id"]

    def contract(node, operations):
        return {"id": node, "checkEnv": "minimal", "protectTests": False, "checks": [
            {"id": check, "required": True, "spec": {"type": "command", "cmd": binding["python"],
             "args": ["-I", "-B", binding["entry"], "dispatch", root, run, node, operation, check],
             "timeoutMs": binding["wall_ms"] + 15000}}
            for operation, check in operations]}

    def verifier(node, operations, successor, *, branch=False):
        return {"id": node, "kind": "verifier", "cwd": binding["run_dir"],
                "contract": contract(node, operations), "next": successor,
                **({"onFailure": "continue"} if branch else {})}

    def router(node, previous, success, otherwise):
        return {"id": node, "kind": "router", "routes": [
            {"when": {"type": "node_succeeded", "node": previous}, "to": success}],
            "default": otherwise}

    nodes = []
    for stage in STAGES:
        gate = stage + "-gate"
        advance = stage + "-advance"
        actions = [("repair-adaptation", "adaptation-goal")]
        if stage == "precision":
            actions.append(("repair-precision", "precision-goal"))
        skill = SKILLS[stage]
        objective = (f"Use the {skill} Skill. Work in the candidate checkout. "
                     "Agent output is not acceptance.\n\n"
                     f"Read `{binding['frozen']}/GOAL.md` and its sibling `task.yaml`.")
        if "skills" in binding:
            objective += (f"\nRead `{binding['skills']}/{skill}/SKILL.md` and use its workflow. "
                          f"Read the current trusted handoff at `{binding['run_dir']}/handoff.json`. "
                          "If the candidate has a BRIEF.md, read it for task-specific context. "
                          "Edit only the frozen write paths. End this stage when the draft is ready "
                          "for the independent checks, even if the next stage still has work. "
                          "Runtime captures the draft after this stage; do not write receipts or run the verifier yourself.")
        nodes.extend([
            {"id": stage + "-goal", "kind": "goal", "engine": binding["engine"], "next": gate,
             "timeoutMs": binding["wall_ms"],
             "objective": objective,
             **({"sandboxMode": "workspace-write"} if "skills" in binding else {})},
            verifier(gate, [("verify", c) for c in gate_checks(binding)[gate]], stage + "-route", branch=True),
            router(stage + "-route", gate, advance, stage + "-repair-adaptation"),
            verifier(advance, [("advance", gate)], "precision-goal" if stage == "adaptation" else "final"),
        ])
        for index, (action, target) in enumerate(actions):
            node = f"{stage}-{action}"
            otherwise = f"{stage}-{actions[index + 1][0]}" if index + 1 < len(actions) else "blocked"
            nodes.extend([verifier(node, [(action, gate)], node + "-route", branch=True),
                          router(node + "-route", node, target, otherwise)])
    # A missed route must terminate without falling through to the run contract.
    nodes.append({"id": "blocked", "kind": "verifier", "cwd": binding["run_dir"],
                  "contract": contract("blocked", [("blocked", "blocked")])})
    nodes.append({"id": "final", "kind": "verifier", "cwd": binding["run_dir"], "contract": "run"})
    return {"name": "modeladapter-" + run, "nodes": nodes,
            "maxNodeVisits": max(8, binding["repair_limit"] + len(binding["checks"]) + 3),
            "contract": contract("final", [("accept", FINAL)])}
