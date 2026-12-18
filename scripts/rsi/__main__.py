"""Run offline RSI experiments. Only selected.json is intended for the next iteration."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from goal.workflow.guidance import HINTS
from goal.workflow.io import Blocked
from task import TaskError
from task.runner import decode_json
from task.schema import canonical, digest, require

from .demo import examples, placement_examples
from .distill import distill
from .skill import build
from .harvest import harvest
from .engine import EMPTY, SPLITS, evaluate, validate_case


def load(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 16_000_000,
            f"expected a regular JSON file up to 16 MB: {path}")
    return decode_json(path.read_bytes())


def markdown(report):
    reasons = {
        "improved": "训练集与留出集均有提升，未发现逐例退步。",
        "no_strict_gain": "至少一个集合的命中数没有增加。",
        "regression": "有案例退步，保留原策略。",
        "untested_change": "存在未在两个集合中分别验证收益的规则变动。",
    }
    lines = ["# RSI 排查建议回归报告", "",
             f"**{report['decision']}**　{reasons[report['reason']]}", "",
             f"案例来源 `{report['source']}`。命中指首项建议符合复核标注。未执行模型训练，结果不代表修复成功或正式验收。", "",
             "| 案例集 | 样本数 | 基线命中 | 候选命中 | 基线未建议 | 候选未建议 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for split, name in zip(SPLITS, ("训练", "留出")):
        s = report["summary"][split]
        lines.append(f"| {name} | {s['total']} | {s['baseline_correct']} | {s['candidate_correct']} | "
                     f"{s['baseline_abstained']} | {s['candidate_abstained']} |")
    lines += ["", "## 逐例比较", "", "| 集合 | 案例 | 诊断信号 | 复核标注 | 基线 | 候选 | 变化 |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in report["results"]:
        values = [row[k] or "—" for k in ("expected", "before", "after")]
        delta = "改善" if row["change"] > 0 else "退步" if row["change"] < 0 else "不变"
        lines.append(f"| {row['split']} | `{row['id'][:12]}` | {', '.join(row['signals'])} | "
                     f"{' | '.join(values)} | {delta} |")
    lines += ["", "## 版本记录", "",
              f"- 基线 `{report['baseline_digest']}`", f"- 候选 `{report['candidate_digest']}`",
              f"- 下一轮使用 [selected.json](selected.json) · `{report['selected_digest']}`",
              "- [逐轮变动与完整结果](report.json) · [复核样本](cases.json)", ""]
    return "\n".join(lines).encode()


def artifacts(rows, baseline, rounds, proposed):
    report, candidate, selected = evaluate(rows, baseline, rounds, proposed)
    data = {"cases.json": rows, "baseline.json": baseline, "candidate.json": candidate,
            "selected.json": selected, "report.json": report}
    return report, {**{k: canonical(v) for k, v in data.items()}, "report.md": markdown(report)}


def verify(directory):
    info = load(directory / "report.json")
    require(isinstance(info, dict) and info.get("mode") in ("fit", "compare"), "invalid report")
    proposed = load(directory / "candidate.json") if info["mode"] == "compare" else None
    report, expected = artifacts(load(directory / "cases.json"), load(directory / "baseline.json"),
                                 info.get("round_limit"), proposed)
    for name, content in expected.items():
        path = directory / name
        require(not path.is_symlink() and path.is_file() and path.stat().st_size == len(content)
                and path.read_bytes() == content, f"replay mismatch: {name}")
    return report


def execute(args):
    if args.cmd == "skill":
        return build(args.directory, args.output, verify, load)
    if args.cmd == "distill":
        require(bool(args.model) == args.allow_model_call, "model use requires --model and --allow-model-call")
        require(not args.output.resolve().is_relative_to(args.directory.resolve()), "keep output outside the run")
        require(not args.output.exists(), "output already exists")
        report = distill(args.directory, load, args.model)
        args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
        (args.output / "drafts.json").write_bytes(canonical(report))
        events = args.output / "events"
        events.mkdir()
        for draft in report["drafts"]:
            sample = draft["event"]
            (events / (sample["id"] + ".json")).write_bytes(canonical(sample))
        return {"pending_review": len(report["drafts"]), "digest": digest(report), "model_usage": report["model_usage"],
                "formal_acceptance": False}
    if args.cmd == "approve":
        # Approval is tied to the exact file the reviewer inspected.
        drafts = load(args.directory / "drafts.json")
        require(digest(drafts) == args.digest, "drafts changed since review")
        rows = []
        for draft in drafts["drafts"]:
            if draft["action"] is None:
                continue
            rows.append(validate_case({"event": draft["event"], "action": draft["action"], "split": "train"}))
        require(rows and len({r["event"]["id"] for r in rows}) == len(rows), "empty or duplicate drafts")
        args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
        for row in rows:
            (args.output / (row["event"]["id"] + ".json")).write_bytes(canonical(row))
        return {"train": len(rows), "unresolved": len(drafts["drafts"]) - len(rows), "formal_acceptance": False}
    if args.cmd == "harvest":
        events, final = harvest(args.directory, load)
        require(not args.output.resolve().is_relative_to(args.directory.resolve()), "keep output outside the run")
        args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
        for sample in events:
            (args.output / (sample["id"] + ".json")).write_bytes(canonical(sample))
        return {"pending_review": len(events), "final_receipt_digest": final, "formal_acceptance": False}
    if args.cmd == "bind":
        report = verify(args.directory)
        require(report["source"] == "official_target" or args.local_only,
                "synthetic and fixture policies require --local-only")
        selected = load(args.directory / "selected.json")
        require(digest(selected) == report["selected_digest"], "selected policy changed")
        config = load(args.config)
        require(isinstance(config, dict) and "collector" in config, "expected managed workflow configuration")
        require(not args.local_only or "target_bridge" not in config, "local policy cannot bind a TARGET bridge")
        require(digest(config.get("rsi_policy", EMPTY)) == report["baseline_digest"], "baseline mismatch")
        require(not args.output.resolve().is_relative_to(args.directory.resolve()), "keep config outside experiment")
        config["rsi_policy"] = selected
        with os.fdopen(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(canonical(config))
        return {"selected_digest": report["selected_digest"], "source": report["source"], "formal_acceptance": False}
    if args.cmd == "review":
        row = validate_case({"event": load(args.event), "split": args.split,
                             "action": None if args.action == "abstain" else args.action})
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output / (row["event"]["id"] + ".json")
        with path.open("xb") as stream:
            stream.write(canonical(row))
        return {"case": str(path), "formal_acceptance": False}
    if args.cmd == "verify":
        report = verify(args.directory)
    else:
        if args.cmd == "demo":
            rows = placement_examples() if args.placement else examples()
        elif args.cases.is_dir():
            rows = [load(path) for path in sorted(args.cases.glob("*.json"))]
        else:
            rows = load(args.cases)
        baseline = load(args.baseline) if args.baseline else EMPTY
        proposed = load(args.candidate) if args.candidate else None
        require(not args.candidate or proposed is not None, "missing proposed policy")
        report, files = artifacts(rows, baseline, args.rounds, proposed)
        args.output.mkdir(parents=True, exist_ok=False)
        for name, content in files.items():
            with (args.output / name).open("xb") as stream:
                stream.write(content)
    return {k: report[k] for k in ("decision", "reason", "source", "summary", "selected_digest", "formal_acceptance")}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="cmd", required=True)
    for name in ("demo", "run"):
        p = commands.add_parser(name)
        if name == "run":
            p.add_argument("--cases", type=Path, required=True, help="case array or directory of reviewed cases")
        else:
            p.add_argument("--placement", action="store_true", help="inject code placement faults")
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--baseline", type=Path)
        p.add_argument("--candidate", type=Path, help="compare a fixed proposal instead of fitting")
        p.add_argument("--rounds", type=int, default=8)
    for name in ("harvest", "bind", "skill", "distill", "approve"):
        p = commands.add_parser(name)
        p.add_argument("directory", type=Path)
        p.add_argument("--output", type=Path, required=True)
        if name == "approve":
            p.add_argument("--digest", required=True)
        if name == "distill":
            p.add_argument("--model")
            p.add_argument("--allow-model-call", action="store_true")
        if name == "bind":
            p.add_argument("--config", type=Path, required=True)
            p.add_argument("--local-only", action="store_true")
    review = commands.add_parser("review")
    review.add_argument("--event", type=Path, required=True)
    review.add_argument("--split", choices=SPLITS, required=True)
    review.add_argument("--action", choices=[*HINTS, "abstain"], required=True)
    review.add_argument("--output", type=Path, required=True)
    commands.add_parser("verify").add_argument("directory", type=Path)
    try:
        print(json.dumps(execute(cli.parse_args(argv)), ensure_ascii=False))
        return 0
    except (TaskError, Blocked, subprocess.SubprocessError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"RSI: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
