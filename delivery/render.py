"""Deterministic Markdown, CSV, SVG and review artifacts."""

from __future__ import annotations

import csv
import html
import io
import json
import math
from decimal import Decimal
from typing import Any
from xml.sax.saxutils import escape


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


def _rule(comparison: dict[str, Any], *, per_step: bool = False) -> str:
    metric = comparison["metric"]
    operator = "<=" if comparison["inclusive"] else "<"
    maximum = "max_rank " if per_step else ""
    return f"{maximum}abs(TARGET.{metric} - BASE.{metric}) {operator} {comparison['atol']}"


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
    title_text = str(payload["title"])
    metric = str(comparison["metric"])
    worst = str(comparison["max_absolute_difference_decimal"])
    atol = str(comparison["atol"])
    svg_title = escape(f"{title_text} — {metric}")
    svg_desc = escape(
        f"最大差 {worst}，容差 {atol}；逐值规则为 {_rule(comparison)}，"
        f"逐 step 规则为 {_rule(comparison, per_step=True)}。"
    )
    title = escape(title_text)
    metric = escape(metric)
    worst = escape(worst)
    atol = escape(atol)
    strict = escape("小于等于" if comparison["inclusive"] else "严格小于")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">\n'
        f'<title id="title">{svg_title}</title>\n'
        f'<desc id="desc">{svg_desc}</desc>\n'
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
            f"- 逐值规则：{_code(_rule(comparison))}。",
            f"- 逐 step 规则：{_code(_rule(comparison, per_step=True))}。"
            f"重放结果：{_text('PASS' if comparison['passed'] else 'FAIL')}。",
            "",
            "| Step | Rank 覆盖 | 逐 step 最大差 | 最差 Rank | 通过 |",
            "| ---: | --- | ---: | ---: | --- |",
        ]
    )
    for row in payload["comparison_by_step"]:
        lines.append(
            f"| {row['step']} | {', '.join(map(str, row['ranks']))} | "
            f"{_cell(row['max_absolute_difference'])} | {row['worst_rank']} | "
            f"{'PASS' if row['passed'] else 'FAIL'} |"
        )
    lines.extend(
        [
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
    patch = payload["patch"]
    metadata = payload.get("metadata") or {}
    lines = [
        f"# {_text(payload['task']['task_id'])}候选变更",
        "",
        f"候选补丁 {_code(patch['sha256'])}，{len(patch['files'])} 个文件，"
        f"+{patch['insertions']} / -{patch['deletions']}。",
        "",
        "## 候选文件",
        "",
        "| 文件 | 新增 | 删除 | 状态 |",
        "| --- | ---: | ---: | --- |",
    ]
    for item in patch["files"]:
        state = "新增" if item["new_file"] else "删除" if item["deleted_file"] else "修改"
        lines.append(f"| {_code(item['path'])} | {item['added']} | {item['removed']} | {state} |")
    lines.extend(["", "## 元数据说明", ""])
    lines.append(_text(metadata.get("summary") or payload["summary"]))
    migration = metadata.get("migration") or {}
    if migration:
        lines.extend(
            [
                "",
                f"- 迁移状态：{_text(migration.get('status', 'not_supplied'))}。",
                *_bullets(migration.get("notes") or []),
            ]
        )
    lines.extend(["", "## 阻止事项", ""])
    if payload["blockers"]:
        for index, blocker in enumerate(payload["blockers"], 1):
            lines.append(f"{index}. {_code(blocker['code'])} — {_text(blocker['message'])}")
    else:
        lines.append("无。")
    lines.extend(["", "## 验证范围", ""])
    tests = ((metadata.get("verification") or {}).get("tests") or [])
    if tests:
        for item in tests:
            details = [
                str(item.get("name", "unnamed")),
                str(item.get("status", "未标记")),
            ]
            if item.get("command"):
                details.append(str(item["command"]))
            if item.get("evidence"):
                details.append(str(item["evidence"]))
            lines.append(f"- {_text('；'.join(details))}")
    else:
        lines.append("- 元数据未提供候选测试记录。")
    status = payload["status"]
    lines.extend(
        [
            f"- 证据回放：历史回执链 {_text(status['historical_acceptance']['status'])}，"
            f"当前验收 {_text(status['current_acceptance']['status'])}，"
            f"补丁链接 {_text(status['patch_linkage']['status'])}。",
            f"- 数值比较：{payload['comparison']['pairs']} 个位置，"
            f"结果 {_text('PASS' if payload['comparison']['passed'] else 'FAIL')}；"
            f"补丁静态检查 {len(patch['blockers'])} 个阻断项。",
            "",
            "## 数值规则",
            "",
            f"- 逐值：{_code(_rule(payload['comparison']))}。",
            f"- 逐 step：{_code(_rule(payload['comparison'], per_step=True))}。",
            "",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def pr_description(payload: dict[str, Any]) -> str:
    status = payload["status"]
    blockers = payload["blockers"]
    patch = payload["patch"]
    metadata = payload.get("metadata") or {}
    summary = " ".join(str(payload["summary"]).split())
    if len(summary) > 240:
        summary = summary[:237].rstrip() + "..."
    migration = metadata.get("migration") or {}
    what_changed = [f"元数据迁移状态：{migration.get('status', 'not_supplied')}。"]
    what_changed.extend((migration.get("notes") or [])[:2])
    files = [
        f"- `{item['path']}`（+{item['added']} / -{item['removed']}）"
        for item in patch["files"][:6]
    ]
    if len(patch["files"]) > 6:
        files.append(f"- 另有 {len(patch['files']) - 6} 个文件。")
    tradeoffs = [
        f"- `{row['code']}` — {' '.join(str(row['message']).split())}"
        for row in blockers[:4]
    ]
    if len(blockers) > 4:
        tradeoffs.append(f"- 另有 {len(blockers) - 4} 个阻止项。")
    if not tradeoffs:
        tradeoffs = ["- 没有阻止项。"]
    tests = ((metadata.get("verification") or {}).get("tests") or [])[:4]
    verification = [
        f"- 元数据记录：{item.get('name', 'unnamed')} — {item.get('status', '未标记')}"
        for item in tests
    ]
    if not verification:
        verification = ["- 元数据未提供候选测试记录。"]
    verification.append(
        f"- 归档回执 {status['historical_acceptance']['status']}；当前验收 "
        f"{status['current_acceptance']['status']}；补丁链接 {status['patch_linkage']['status']}。"
    )
    lines = [
        f"# feat(candidate): {payload['task']['task_id']} 候选补丁",
        "",
        "## Why",
        _text(summary),
        "",
        "## What changed",
        *_bullets(what_changed),
        "",
        "## Scope",
        f"- 候选补丁 {len(patch['files'])} 个文件，+{patch['insertions']} / -{patch['deletions']}。",
        f"- SHA-256：`{patch['sha256']}`。",
        "",
        "## Tradeoffs",
        *tradeoffs,
        "",
        "## Blast Radius",
        *files,
        "",
        "## Verification",
        *verification,
    ]
    if len(lines) > 40:
        raise ValueError("generated PR description exceeds 40 lines")
    return "\n".join(lines).rstrip() + "\n"
