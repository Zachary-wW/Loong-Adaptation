"""Draft diagnostic actions from hash-checked repair snapshots. Never run candidate code."""

import re
import subprocess
import tempfile
from pathlib import Path

from goal.workflow.guidance import HINTS
from judge.bindings import snapshot_digest
from judge.model import sha256
from task import TaskError
from task.runner import decode_json
from task.schema import canonical, digest, require

from .engine import validate_case
from .harvest import harvest
from .probe import usage

TERMS = {
    "registration": ("registry", "register", "schema"),
    "dataset": ("dataset",),
    "builder": ("builder",),
    "sampler": ("sampler",),
    "sample_order": ("sample_ids", "shuffle", "sample_order"),
    "trainer": ("trainer",),
    "forward": ("forward", "mask", "loss"),
    "update": ("optimizer", "scheduler", "backward", "grad"),
}
ACTIONS = {"registry": "registration", "schema": "registration", "loss_drift": None}


def snapshot(root, candidate):
    sha256(candidate.removeprefix("c-"), "snapshot")
    tree = root / "snapshots" / candidate
    require(tree.resolve(strict=True) == tree and candidate == "c-" + snapshot_digest(tree),
            "snapshot identity mismatch")
    return tree


def changes(root, before, after):
    trees = [snapshot(root, name) for name in (before, after)]
    paths = {p.relative_to(t) for t in trees for p in t.rglob("*")
             if p.is_file() and p.suffix.lower() in (".py", ".json", ".yaml", ".yml", ".toml", ".sh")}
    terms = set()
    changed = skipped = 0
    for path in sorted(paths):
        files = [tree / path for tree in trees]
        if any(f.exists() and (not f.is_file() or f.stat().st_size > 1_000_000) for f in files):
            skipped += 1
            continue
        texts = [f.read_bytes() if f.exists() else b"" for f in files]
        if texts[0] == texts[1]:
            continue
        changed += 1
        lines = set(texts[0].splitlines()) ^ set(texts[1].splitlines())
        if path.suffix == ".json":
            try:
                left, right = [decode_json(raw) if raw else {} for raw in texts]
                if isinstance(left, dict) and isinstance(right, dict):
                    lines = {k.encode() for k in left.keys() | right.keys() if left.get(k) != right.get(k)}
            except (ValueError, TaskError):
                skipped += 1
                continue
        text = b" ".join(lines).lower()
        tokens = set(re.findall(rb"[a-z0-9]+", text))
        for action, words in TERMS.items():
            if any(word.encode() in tokens or ("_" in word and word.encode() in text) for word in words):
                terms.add(action)
    for name in (before, after):
        snapshot(root, name)
    return {"changed_files": changed, "skipped_files": skipped, "components": sorted(terms)}


def infer(summary):
    signals = summary["signals"]
    components = summary["components"]
    if len(signals) != 1 or len(components) != 1 or summary["skipped_files"]:
        return None
    signal, action = signals[0], components[0]
    if signal == "loss_drift":
        return action if action in ("forward", "update") else None
    return action if ACTIONS.get(signal, signal) == action else None


def model_actions(inputs, model):
    # Send only closed vocabulary and counts, never paths, patches or logs.
    prompt = canonical({"instructions": "Do not use tools. For each failed gate followed by a different passing "
                        "candidate, infer a first diagnostic from the signals and components changed between "
                        "snapshots. Use null if ambiguous. Return only a JSON array of action IDs or nulls in order.",
                        "actions": HINTS, "observations": inputs})
    require(len(prompt) <= 8192, "model input exceeds 8 KiB")
    with tempfile.TemporaryDirectory() as tmp:
        answer = Path(tmp) / "actions.json"
        argv = ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
                "--model", model, "--output-last-message", str(answer), "-"]
        child = subprocess.run(argv, input=prompt, cwd=tmp, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                               timeout=120, check=True)
        require(answer.is_file() and not answer.is_symlink() and answer.stat().st_size <= 4096, "invalid response")
        labels = decode_json(answer.read_bytes())
        require(isinstance(labels, list) and len(labels) == len(inputs), "one action per event required")
        require(all(a is None or (isinstance(a, str) and a in HINTS and a in row["components"])
                    for row, a in zip(inputs, labels)), "unsupported model action")
        return labels, usage(child.stderr.decode(errors="replace"))


def distill(directory, load, model=None):
    pairs = {}
    root = directory.resolve(strict=True)
    events, final = harvest(root, load, pairs=pairs)
    require(events, "no supported repair events")
    inputs = [{"signals": sample["signals"], **changes(root, *pairs[sample["id"]])} for sample in events]
    labels, meta = ([infer(row) for row in inputs], None) if not model else model_actions(inputs, model)
    drafts = []
    for sample, summary, label in zip(events, inputs, labels):
        validate_case({"event": sample, "action": label, "split": "train"})
        require(label is None or label in summary["components"], "action not supported by the patch")
        drafts.append({"event": sample, "action": label, "snapshots": pairs[sample["id"]],
                       "changes": summary, "needs_review": True})
    return {"drafts": drafts, "source": events[0]["source"], "final_receipt_digest": final,
            "model_usage": meta, "inputs_digest": digest(inputs), "formal_acceptance": False}
