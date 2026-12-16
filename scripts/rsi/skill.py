"""Render a review-only patch to the two canonical training Skills."""

import difflib
import hashlib
import subprocess
import tempfile
from pathlib import Path

from goal.workflow.guidance import HINTS, SIGNALS
from goal.workflow.spec import SKILLS
from task.schema import canonical, digest, require

ROOT = Path(__file__).resolve().parents[2]
START = "<!-- RSI diagnostics begin -->"
END = "<!-- RSI diagnostics end -->"


def render(text, rules):
    require(text.count(START) == text.count(END) <= 1, "ambiguous RSI section")
    if START in text:
        left, _, tail = text.partition(START)
        require(END in tail, "malformed RSI section")
        text = left.rstrip() + "\n" + tail.split(END, 1)[1].lstrip("\n")
    if not rules:
        return text
    lines = [START, "## First checks after a repairable failure", "",
             "Use the first matching signal only when the current handoff authorizes repair.",
             "Treat the suggestion as a hypothesis. Confirm it against the current evidence.", ""]
    for key in SIGNALS:
        if key in rules:
            lines.append(f"- `{key}` → `{rules[key]}` — {HINTS[rules[key]]}")
    return text.rstrip() + "\n\n" + "\n".join([*lines, END]) + "\n"


def build(directory, output, verify, load):
    report = verify(directory)
    require(report["decision"] == "KEEP", "no improving policy to export")
    baseline = load(directory / "baseline.json")
    require(digest(baseline) == report["baseline_digest"], "baseline policy changed")
    policy = load(directory / "selected.json")
    require(digest(policy) == report["selected_digest"], "selected policy changed")
    require(not output.resolve().is_relative_to(directory.resolve()), "keep patch outside experiment")
    patch, files = [], {}
    with tempfile.TemporaryDirectory() as temp:
        for stage, skill in SKILLS.items():
            path = f"skills/{skill}/SKILL.md"
            source = ROOT / path
            require(source.resolve() == source, "expected canonical Skill")
            before = source.read_text()
            prior = {key: value for key, value in baseline["rules"].items()
                     if (stage == "precision") == (key == "loss_drift")}
            if START in before:
                require(render(before, prior) == before, "installed RSI section differs from baseline")
            rules = {key: value for key, value in policy["rules"].items()
                     if (stage == "precision") == (key == "loss_drift")}
            after = render(before, rules)
            if before == after:
                continue
            staged = Path(temp) / path
            staged.parent.mkdir(parents=True)
            staged.write_text(before)
            files[path] = {"before": hashlib.sha256(before.encode()).hexdigest(),
                           "after": hashlib.sha256(after.encode()).hexdigest()}
            patch.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                              fromfile="a/" + path, tofile="b/" + path))
        require(files, "skills already match selected rules")
        raw = "".join(patch).encode()
        subprocess.run(["git", "apply", "--whitespace=error", "-"], input=raw, cwd=temp, check=True)
        for path, hashes in files.items():
            require(hashlib.sha256((Path(temp) / path).read_bytes()).hexdigest() == hashes["after"],
                    "patch did not reproduce the candidate")
    metadata = {"source": report["source"], "policy_digest": digest(policy), "files": files,
                "patch_sha256": hashlib.sha256(raw).hexdigest(), "summary": report["summary"],
                "review_required": True, "formal_acceptance": False}
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (output / "skills.patch").write_bytes(raw)
    (output / "manifest.json").write_bytes(canonical(metadata))
    return metadata
