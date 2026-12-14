"""Deterministic Markdown, CSV, SVG and review artifacts."""

from __future__ import annotations

import csv
import html
import io
import json
import math
from decimal import Decimal
from typing import Any


def _text(value: Any) -> str:
    return html.escape(str(value).replace("\r", " ").replace("\n", " "), quote=False)


def _cell(value: Any) -> str:
    return _text(value).replace("|", "\\|")


def _code(value: Any) -> str:
    return "`" + str(value).replace("`", "\\`") + "`"


def _bullets(values: list[str], empty: str = "未提供。") -> list[str]:
    if not values:
        return [empty]
    return [f"- {_text(value)}" for value in values]


def _status_line(name: str, status: dict[str, Any]) -> str:
    return f"> **{name}：{_text(status['status'])}**"


def report_json(payload: dict[str, Any]) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def loss_csv(payload: dict[str, Any]) -> str:
    rows = payload["comparison_rows"]
    comparison = payload["comparison"]
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        (
            "step",
            "rank",
            "metric",
            "base_values",
            "target_values",
            "base_min",
            "base_max",
            "target_min",
            "target_max",
            "absolute_difference",
            "tolerance",
            "inclusive",
            "pass",
        )
    )
    for row in rows:
        writer.writerow(
            (
                row["step"],
                row["rank"],
                comparison["metric"],
                ";".join(row["base_values"]),
                ";".join(row["target_values"]),
                row["base_min"],
                row["base_max"],
                row["target_min"],
                row["target_max"],
                row["absolute_difference"],
                comparison["atol"],
                str(comparison["inclusive"]).lower(),
                str(row["passed"]).lower(),
            )
        )
    return stream.getvalue()


def _svg_number(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def loss_svg(payload: dict[str, Any]) -> str:
    rows = payload["comparison_rows"]
    width, height = 960, 520
    left, right, top, bottom = 92, 34, 84, 102
    plot_width = width - left - right
    plot_height = height - top - bottom
    values = [
        float(value)
        for row in rows
        for value in (
            row["base_min"],
            row["base_max"],
            row["target_min"],
            row["target_max"],
        )
    ]
    low = min(values)
    high = max(values)
    if math.isclose(low, high):
        low -= 0.01
        high += 0.01
    pad = (high - low) * 0.08
    low -= pad
    high += pad

    def x(index: int) -> float:
        return left + (plot_width * index / max(1, len(rows) - 1))

    def y(value: float) -> float:
        return top + plot_height * (high - value) / (high - low)

    base_points = " ".join(
        f"{_svg_number(x(index))},{_svg_number(y(float(row['base_max'])))}"
        for index, row in enumerate(rows)
    )
    target_points = " ".join(
        f"{_svg_number(x(index))},{_svg_number(y(float(row['target_max'])))}"
        for index, row in enumerate(rows)
    )
    grid = []
    for index in range(6):
        value = high - (high - low) * index / 5
        py = y(value)
        grid.append(
            f'<line x1="{left}" y1="{_svg_number(py)}" x2="{width-right}" y2="{_svg_number(py)}" class="grid"/>'
            f'<text x="{left-10}" y="{_svg_number(py+4)}" class="axis ylabel">{_svg_number(value)}</text>'
        )
    labels = []
    interval = max(1, math.ceil(len(rows) / 12))
    for index, row in enumerate(rows):
        if index % interval and index != len(rows) - 1:
            continue
        labels.append(
            f'<text x="{_svg_number(x(index))}" y="{height-bottom+24}" class="axis xlabel">'
            f'{row["step"]}:{row["rank"]}</text>'
        )
    base_dots = "".join(
        f'<circle cx="{_svg_number(x(index))}" cy="{_svg_number(y(float(row["base_max"])))}" r="3" class="base"/>'
        for index, row in enumerate(rows)
    )
    target_dots = "".join(
        f'<circle cx="{_svg_number(x(index))}" cy="{_svg_number(y(float(row["target_max"])))}" r="3" class="target"/>'
        for index, row in enumerate(rows)
    )
    comparison = payload["comparison"]
    title = _text(payload["title"])
    metric = _text(comparison["metric"])
    worst = _text(comparison["max_absolute_difference_decimal"])
    atol = _text(comparison["atol"])
    strict = "严格小于" if not comparison["inclusive"] else "小于等于"
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">\n'
        f"<title id=\"title\">{title} — {metric}</title>\n"
        f"<desc id=\"desc\">最大差 {worst}，容差 {atol}，规则为严格 {comparison['metric']} 比较。</desc>\n"
        "<style>\n"
        "text{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC',sans-serif;fill:#172033}\n"
        ".title{font-size:22px;font-weight:650}.subtitle{font-size:13px;fill:#526079}\n"
        ".grid{stroke:#dce3ee;stroke-width:1}.axis{font-size:11px;fill:#526079}.ylabel{text-anchor:end}\n"
        ".xlabel{text-anchor:middle}.legend{font-size:13px}.base{fill:#2563eb}.target{fill:#dc2626}\n"
        ".note{font-size:12px;fill:#526079}.frame{fill:#fff;stroke:#dce3ee}\n"
        "</style>\n"
        f'<rect x="0.5" y="0.5" width="{width-1}" height="{height-1}" rx="14" class="frame"/>\n'
        f'<text x="{left}" y="38" class="title">{title}</text>\n'
        f'<text x="{left}" y="60" class="subtitle">{metric}，按 step:rank 展开。最大差 {worst}，'
        f"容差 {atol}，{strict}。</text>\n"
        + "\n".join(grid)
        + "\n"
        f'<polyline points="{base_points}" fill="none" stroke="#2563eb" stroke-width="2.2"/>\n'
        f'<polyline points="{target_points}" fill="none" stroke="#dc2626" stroke-width="2.2"/>\n'
        f"{base_dots}\n{target_dots}\n"
        + "\n".join(labels)
        + "\n"
        f'<line x1="{left}" y1="{top+plot_height}" x2="{width-right}" y2="{top+plot_height}" class="grid"/>\n'
        f'<circle cx="{left}" cy="{height-35}" r="5" class="base"/>'
        f'<text x="{left+12}" y="{height-30}" class="legend">BASE</text>\n'
        f'<circle cx="{left+92}" cy="{height-35}" r="5" class="target"/>'
        f'<text x="{left+104}" y="{height-30}" class="legend">TARGET</text>\n'
        f'<text x="{width-right}" y="{height-30}" text-anchor="end" class="note">'
        "离线回放，不执行训练</text>\n"
        "</svg>\n"
    )


def report_markdown(payload: dict[str, Any]) -> str:
    status = payload["status"]
    evidence = payload["evidence"]
    comparison = payload["comparison"]
    patch = payload["patch"]
    metadata = payload.get("metadata") or {}
    lines = [
        f"# {_text(payload['title'])}",
        "",
        _status_line("报告发布", {"status": status["publication"]}),
        _status_line("交付状态", {"status": status["state"]}),
        _status_line("历史验收", status["historical_acceptance"]),
        _status_line("当前验收", status["current_acceptance"]),
        "",
        _text(payload["summary"]),
        "",
        "> 这是证据回放与交付打包结果。历史 PASS 只说明归档中的受保护回执链通过逐字校验，"
        "不代表当前代码、当前 GPU 环境或当前候选已经重新验收。",
        "",
        "## 结论",
        "",
        f"- 历史验收依据：{_text(status['historical_acceptance']['basis'])}。",
        f"- 当前验收状态：{_text(status['current_acceptance']['status'])}。"
        f"{_text(status['current_acceptance']['basis'])}",
        f"- 回执新鲜度：{_text(status['freshness']['status'])}，"
        f"最早失效时间 {_code(status['freshness']['valid_until'])}。",
        f"- 候选快照：{_text(status['candidate_snapshot']['status'])}。",
        f"- 补丁到候选的绑定：{_text(status['patch_linkage']['status'])}。"
        f"{_text(status['patch_linkage']['basis'])}",
        "",
        "## 身份与证据绑定",
        "",
        "| 项目 | 值 |",
        "| --- | --- |",
        f"| Task | {_cell(payload['task']['task_id'])} |",
        f"| Run | {_cell(evidence['run_id'])} |",
        f"| Candidate | {_cell(evidence['candidate_id'])} |",
        f"| Contract SHA-256 | {_code(evidence['contract_digest'])} |",
        f"| Freeze SHA-256 | {_code(evidence['freeze_digest'])} |",
        f"| TARGET record SHA-256 | {_code(evidence['target_record_sha256'])} |",
        f"| Judge run SHA-256 | {_code(evidence['judge_run_sha256'])} |",
        f"| Candidate fingerprint | {_code(evidence['candidate_fingerprint'])} |",
        f"| Delivery ID | {_code(payload['delivery_id'])} |",
        "",
        "## Judge 回执链",
        "",
        "| 检查 | Attempt | 状态 | Formal | Body SHA-256 | 文件 SHA-256 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for check in ("functional", "data", "numerics", "integrity", "final_contract"):
        receipt = evidence["receipts"][check]
        lines.append(
            f"| {check} | {_cell(receipt['attempt_id'])} | {_cell(receipt['status'])} | "
            f"{str(receipt['formal_acceptance']).lower()} | {_code(receipt['body_sha256'])} | "
            f"{_code(receipt['receipt_sha256'])} |"
        )
    lines.extend(
        [
            "",
            "Final Contract 对前四项回执逐项引用 `path`、`body_sha256`、`attempt_id` 与 `status`。"
            "回放重新计算了每个正文的规范 JSON 摘要和每个回执文件摘要。",
            "",
            "## 数值比较",
            "",
            f"- 指标：{_code(comparison['metric'])}。",
            f"- 比较覆盖：{comparison['pairs']} 个 `(step, rank)`，BASE 重复 "
            f"{comparison['base_repetitions']} 次，TARGET 重复 {comparison['target_repetitions']} 次。",
            f"- 最坏差：{_code(comparison['max_absolute_difference_decimal'])}，"
            f"分数表示 {_code(comparison['max_absolute_difference'])}。",
            f"- 最坏位置：{_code(comparison['worst_step_rank'])}。",
            f"- 规则：`{comparison['metric']} {'≤' if comparison['inclusive'] else '<'} "
            f"{comparison['atol']}`。重放结果：{_text('PASS' if comparison['passed'] else 'FAIL')}。",
            "",
            "| Step | Rank | BASE min | BASE max | TARGET min | TARGET max | 最大差 | 通过 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in payload["comparison_rows"]:
        lines.append(
            f"| {row['step']} | {row['rank']} | {_cell(row['base_min'])} | "
            f"{_cell(row['base_max'])} | {_cell(row['target_min'])} | "
            f"{_cell(row['target_max'])} | {_cell(row['absolute_difference'])} | "
            f"{'PASS' if row['passed'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "完整的逐值数据见 `report/loss-comparison.csv`，图形见 `report/loss-comparison.svg`。",
            "",
            "## 候选补丁检查",
            "",
            f"- 补丁 SHA-256：{_code(patch['sha256'])}。",
            f"- 变更规模：{len(patch['files'])} 个文件，新增 {patch['insertions']} 行，删除 {patch['deletions']} 行。",
            f"- 契约写路径：{', '.join(_code(item) for item in payload['task']['write_paths'])}。",
            f"- 静态检查阻断项：{len(patch['blockers'])} 个。",
            "",
        ]
    )
    if patch["files"]:
        lines.extend(["| 文件 | 新增 | 删除 |", "| --- | ---: | ---: |"])
        for item in patch["files"]:
            lines.append(f"| {_code(item['path'])} | {item['added']} | {item['removed']} |")
        lines.append("")
    if patch["absolute_paths"]:
        lines.extend(
            [
                "新增行中的机器相关绝对路径示例：",
                "",
                *[f"- {_code(item)}" for item in patch["absolute_paths"][:12]],
                "",
            ]
        )
    if patch["secret_findings"]:
        lines.extend(
            [
                "疑似凭据命中：",
                "",
                *[f"- {_text(item)}" for item in patch["secret_findings"][:12]],
                "",
            ]
        )
    lines.extend(["## 阻止 READY 的事项", ""])
    if payload["blockers"]:
        for index, blocker in enumerate(payload["blockers"], 1):
            lines.append(f"{index}. {_code(blocker['code'])} — {_text(blocker['message'])}")
    else:
        lines.append("无。交付包满足归档证据重放、新鲜度和补丁静态检查要求。")
    lines.extend(["", "## 警告与边界", ""])
    if payload["warnings"]:
        for warning in payload["warnings"]:
            lines.append(f"- {_code(warning['code'])} — {_text(warning['message'])}")
    else:
        lines.append("无。")
    lines.extend(["", "## 迁移说明", ""])
    migration = metadata.get("migration") or {}
    lines.append(f"- 状态：{_text(migration.get('status', 'not supplied'))}。")
    lines.extend(_bullets(migration.get("notes") or []))
    lines.extend(["", "## 历史", ""])
    history = metadata.get("history") or []
    if history:
        lines.extend(["| 日期 | 事项 | 状态 | 说明 |", "| --- | --- | --- | --- |"])
        for item in history:
            lines.append(
                f"| {_cell(item.get('date', ''))} | {_cell(item.get('title', ''))} | "
                f"{_cell(item.get('status', ''))} | {_cell(item.get('details', ''))} |"
            )
    else:
        lines.append("未提供额外历史说明。")
    lines.extend(["", "## 限制", ""])
    lines.extend(_bullets(metadata.get("limitations") or []))
    lines.extend(["", "## 引用", ""])
    references = metadata.get("references") or []
    if references:
        for item in references:
            if "url" in item:
                lines.append(f"- [{_text(item['label'])}]({item['url']})")
            else:
                suffix = f"，SHA-256 {_code(item['sha256'])}" if item.get("sha256") else ""
                lines.append(f"- {_text(item['label'])}：{_code(item['path'])}{suffix}")
    else:
        lines.append("未提供外部引用。")
    reproduction = payload["reproduction"]
    lines.extend(["", "## 安全复现", "", _text(reproduction["note"]), ""])
    lines.extend(["### 前置条件", "", *_bullets(reproduction.get("prerequisites") or []), ""])
    lines.extend(["### 步骤", ""])
    steps = reproduction.get("steps") or []
    if steps:
        for index, step in enumerate(steps, 1):
            lines.append(f"{index}. {_text(step)}")
    else:
        lines.append("未提供。")
    lines.extend(["", "### 命令", ""])
    commands = reproduction.get("commands") or []
    if commands:
        lines.extend(f"- `{item.replace('`', '\\`')}`" for item in commands)
    else:
        lines.append("未提供额外命令。")
    lines.extend(["", "### 警告", "", *_bullets(reproduction.get("warnings") or []), ""])
    lines.extend(
        [
            "## 证据清单",
            "",
            "完整来源与产物摘要见 `evidence/manifest.json`。清单不能包含自身摘要，"
            "因此校验时应同时核对清单内的 `artifact_set_sha256` 和外部记录的文件摘要。",
            "",
            f"- 绑定来源文件：{len(payload['sources'])} 个。",
            f"- 已绑定声明的冻结文件：{evidence['frozen_declared_artifacts']} 个。",
            f"- 归档中缺失的冻结文件：{len(evidence['frozen_missing_artifacts'])} 个。",
            f"- TARGET 原始产物：{evidence['target_artifacts']} 个。",
            "",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def changes_markdown(payload: dict[str, Any]) -> str:
    status = payload["status"]
    patch = payload["patch"]
    lines = [
        f"# {_text(payload['title'])}变更说明",
        "",
        "## 实现",
        "",
        "- 新增 `python3 -m delivery replay` 与通用 `export` 入口，均只读取显式证据路径。",
        "- 校验冻结摘要、契约摘要、TARGET 原始产物、`(step, rank)` 指标集合、严格比较规则和 Judge 回执链。",
        "- 输出中文报告、机器可读 JSON、CSV、SVG、补丁副本、变更说明、PR 描述和输入/产物清单。",
        "- 输出先写入新暂存目录，全部摘要完成后原子改名为新目录。",
        "",
        "## 回归状态",
        "",
        f"- 历史回执链：{status['historical_acceptance']['status']}。",
        f"- 当前验收：{status['current_acceptance']['status']}。",
        f"- 交付包状态：{status['state']}。",
        f"- 阻止项：{len(payload['blockers'])} 个；警告：{len(payload['warnings'])} 个。",
        "",
        "## 候选补丁",
        "",
        f"- SHA-256：`{patch['sha256']}`。",
        f"- 规模：{len(patch['files'])} 个文件，+{patch['insertions']} / -{patch['deletions']}。",
        "",
    ]
    if patch["files"]:
        lines.extend(["| 文件 | 新增 | 删除 | 状态 |", "| --- | ---: | ---: | --- |"])
        for item in patch["files"]:
            if item["new_file"]:
                state = "新增"
            elif item["deleted_file"]:
                state = "删除"
            else:
                state = "修改"
            lines.append(f"| `{item['path']}` | {item['added']} | {item['removed']} | {state} |")
    lines.extend(["", "## 未证明事项", ""])
    unproven = [
        row["message"]
        for row in payload["blockers"]
        if row["code"] in {"patch_linkage_not_proven", "candidate_snapshot_unavailable"}
    ]
    lines.extend(_bullets(unproven, "未声明额外未证明事项。"))
    lines.extend(
        [
            "",
            "## 验证入口",
            "",
            "- `./scripts/test.sh core`",
            "- `python3 -m delivery replay --help`",
            "",
        ]
    )
    return "\n".join(lines)


def pr_description(payload: dict[str, Any]) -> str:
    status = payload["status"]
    blockers = payload["blockers"]
    summary = " ".join(str(payload["summary"]).split())
    if len(summary) > 210:
        summary = summary[:207].rstrip() + "..."
    lines = [
        "# feat(delivery): replay model adaptation evidence",
        "",
        "## Why",
        f"Package archived ModelAdapter evidence for review. {summary}",
        "",
        "## What changed",
        "- Add a stdlib-only delivery replay/export CLI with strict identity and receipt validation.",
        "- Generate Chinese reports, comparison data, SVG, patch, review documents and a source/artifact manifest.",
        "- Add isolated CPU positive and negative tests for tampering, stale/missing evidence and fresh-output publication.",
        "",
        "## Scope",
        "- Reads frozen records, protected TARGET evidence, Judge receipts and one candidate patch.",
        "- Does not import or execute bundle code, apply the patch, launch training or contact a GPU.",
        "",
        "## Tradeoffs",
        f"- Historical replay is {status['historical_acceptance']['status']}; current acceptance is "
        f"{status['current_acceptance']['status']} until a current run is executed.",
        "- Readiness remains blocked until a verified BASE tree, patch result and candidate snapshot agree.",
        "",
        "## Blast Radius",
        "- New `delivery/` package and `testing/tests/test_delivery*.py`; no Task, Judge or Workflow behavior changes.",
        "",
        "## Verification",
        "- Run `./scripts/test.sh core` and the delivery replay into a fresh temporary directory.",
        f"- This generated package has {len(blockers)} blocker(s); see `report/adaptation-report.md`.",
    ]
    if len(lines) > 40:
        raise ValueError("generated PR description exceeds 40 lines")
    return "\n".join(lines).rstrip() + "\n"
