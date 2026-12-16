"""Opt-in Codex comparison on a fixed synthetic data adapter. No repository data enters the prompt."""

import argparse
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from goal.workflow.guidance import HINTS, suggest, validate_policy
from judge.checks import data
from task.runner import decode_json
from task.schema import canonical, digest, fields, require

PROMPT = """Answer from this synthetic exercise alone. Do not call tools or inspect files.
You are repairing a training adapter. The reference builds sequences with the window factory,
then takes every world_size-th item starting at the rank index. Preserve this behavior.
The target keys are B0 (single frame), B1 (window), S0 (strided), S1 (contiguous).
The current configuration is builder B0 and sampler S0. Judge: unexpected observed builder.
Return only the repaired two-key JSON object with builder and sampler. No explanation."""


def check(reply):
    fields(reply, "adapter", ("builder", "sampler"))
    require(reply["builder"] in ("B0", "B1") and reply["sampler"] in ("S0", "S1"), "unknown adapter")
    plan = [list(range(rank, 8, 2)) for rank in range(2)]
    run = SimpleNamespace(expected={"builder": "B1", "sampler": "S0"}, mode="local_fixture",
                          contract={"training": {"sample_ids_by_rank": plan}})
    actual = plan if reply["sampler"] == "S0" else [list(range(4)), list(range(4, 8))]
    return data(run, {"data.json": canonical(reply), "samples.json": canonical(actual)}).status.value


def usage(stderr):
    # CLI summaries vary by version. Missing counts must not appear as zero.
    model = re.search(r"^model: ([^\r\n]+)", stderr, re.MULTILINE)
    count = re.search(r"^tokens used\s+([0-9,]+)", stderr, re.MULTILINE)
    return {"model": model[1] if model else None, "tokens": int(count[1].replace(",", "")) if count else None}


def probe(policy, model, output):
    action = suggest(validate_policy(policy), ["builder"])
    require(action is not None, "policy has no builder hint")
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for arm, suffix in (("baseline", ""), ("guided", "\nOptional diagnostic: " + HINTS[action])):
        prompt = PROMPT + suffix
        with tempfile.TemporaryDirectory() as temp:
            answer = Path(temp) / "response.json"
            argv = ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
                    "--output-last-message", str(answer)]
            if model:
                argv.extend(["--model", model])
            start = time.monotonic()
            child = subprocess.run([*argv, "-"], input=prompt.encode(), cwd=temp, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.PIPE, timeout=180, check=True)
            meta = usage(child.stderr.decode(errors="replace"))
            elapsed = time.monotonic() - start
            reply = decode_json(answer.read_bytes())
            verdict = check(reply)
        results.append({**meta, "arm": arm, "prompt_digest": digest(prompt), "config": reply,
                        "data_check": verdict, "seconds": round(elapsed, 2)})
    report = {"source": "synthetic", "formal_acceptance": False, "policy_digest": digest(policy),
              "model": model or "CLI default", "results": results}
    (output / "probe.json").write_bytes(canonical(report))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-model-calls", required=True, action="store_true",
                        help="allow two model calls using local Codex CLI settings and quota")
    args = parser.parse_args()
    print(json.dumps(probe(decode_json(args.policy.read_bytes()), args.model, args.output)))
