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
    return "`" + str(value).replace("\n", " ").replace("\r", " ").replace("`", "ˋ") + "`"


def _bullets(values: list[str], empty: str = "未提供。") -> list[str]:
    if not values:
        return [empty]
    return [f"- {_text(value)}" for value in values]


def _rule(comparison: dict[str, Any], *, per_step: bool = False) -> str:
    metric = comparison["metric"]
    operator = "<=" if comparison["inclusive"] else "<"
    maximum = "max_rank " if per_step else ""
    return f"{maximum}abs(TARGET.{metric} - BASE.{metric}) {operator} {comparison['atol']}"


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


def _change_map(metadata):
    rows = (metadata.get("migration") or {}).get("changes") or []
    if not rows:
        return ["未提供逐文件映射。参考版本和变更以迁移说明及补丁为准。"]
    return [
        "| 参考代码与版本 | 候选文件 | 本次变更 |", "| --- | --- | --- |",
        *(f"| {_cell(r['source'])} | {_cell(r['target'])} | {_cell(r['change'])} |" for r in rows),
    ]


_PERF = {"samples_s": "吞吐量 (samples/s)", "p50_ms": "步耗时 p50 (ms)",
         "p95_ms": "步耗时 p95 (ms)", "peak_gib": "峰值显存 (GiB)"}


def _performance(payload, *, compact=False):
    perf = payload.get("performance") or {}
    if perf.get("status") != "REPORTED":
        if payload.get("log_timing"):
            return _log_performance(payload["log_timing"], compact=compact)
        return ["- 未找到完整、可配对的性能记录，无法比较吞吐量、步耗时和峰值显存。"]
    metrics, spec = perf["metrics"], perf["workload"]
    if compact:
        changes = "，".join(f"{label} {metrics[key]['delta_pct']:+.2f}%"
                            for key, label in _PERF.items())
        return [f"- 性能对比（外部记录，TARGET 相对 BASE）{changes}。"]
    return [
        f"外部记录，未计入 Judge 验收。{_text(spec['hardware'])} × {spec['world_size']}，"
        f"{_text(spec['precision'])}，{_text(spec['parallelism'])}，全局 batch {spec['global_batch']}。"
        f"每轮排除预热 {spec['warmup_steps']} 步，比较 {spec['measured_steps']} 步，"
        f"取 {len(perf['windows']['base'])} 轮的中位数。逐轮数据见报告 JSON。",
        "",
        "| 指标 | 参考代码库 | LoongForge | 相对变化 |", "| --- | ---: | ---: | ---: |",
        *(f"| {label} | {metrics[k]['base']:.3f} | {metrics[k]['target']:.3f} | "
          f"{metrics[k]['delta_pct']:+.2f}% |" for k, label in _PERF.items()),
    ]


def _reference_material(inputs):
    def revision(item, *, shorten=False):
        name, version = item["name"], item["version"]
        if not version or version == name:
            return _code(name)
        return _code(f"{name}@{version[:7] if shorten else version}")

    rows = [("模型", _text(inputs["model"]))]
    sources = inputs["sources"]
    if sources:
        versioned = [item for item in sources if len(item["version"]) in (40, 64)
                     and all(c in "0123456789abcdef" for c in item["version"])]
        rows.append(("参考代码", "、".join(revision(x, shorten=bool(versioned)) for x in versioned or sources)))
        if versioned and len(versioned) < len(sources):
            rows.append(("其他依赖", "、".join(_code(item["name"]) for item in sources
                                               if item not in versioned)))
    assets = inputs["assets"]
    labels = {"checkpoint": "初始权重（CKPT）", "dataset": "训练数据", "tokenizer": "分词器",
              "fast_tokenizer": "快速分词器", "norm_stats": "归一化统计", "config": "训练配置",
              "approved_config": "批准的配置", "probe": "数据探针"}
    for key in dict.fromkeys([*labels, *assets]):
        if key in assets:
            item = assets[key]
            rows.append((labels.get(key, key), _code(item["name"])))
    if inputs.get("landing_dir"):
        rows.append(("LoongForge 适配目录", _code(inputs["landing_dir"])))
    return ["| 输入 | 本次使用 |", "| --- | --- |",
            *(f"| {_cell(label)} | {value.replace('|', '&#124;')} |" for label, value in rows)]


def _adaptation_details(payload):
    migration = (payload.get("metadata") or {}).get("migration") or {}
    patch = payload["patch"]
    rows = migration.get("changes") or []
    lines = [
        f"候选补丁改动 **{len(patch['files'])} 个文件**，新增 {patch['insertions']:,} 行，"
        f"删除 {patch['deletions']:,} 行。[逐文件变更](../changes.md) · [完整补丁](../code/adaptation.patch)",
        "",
    ]
    explained = set()
    for row in rows:
        paths = [row["target"], *row.get("related_files", [])]
        explained.update(paths)
        component = row.get("component") or paths[0].split("/")[-1]
        lines += [
            f"### {_text(component)}", "", _text(row["change"]), "",
            f"- 参考实现　{_text(row['source'])}",
            f"- LoongForge　{_code(paths[0])}" + (f" 等 {len(paths)} 个文件" if len(paths) > 1 else ""),
            "",
        ]
        if len(paths) > 1:
            lines += ["<details><summary>其余相关文件</summary>", "",
                      *(f"- {_code(path)}" for path in paths[1:]), "", "</details>", ""]
    if not rows and migration.get("notes"):
        lines += [*_bullets(migration["notes"]), ""]
    missing = [row["path"] for row in patch["files"]
               if row["path"] not in explained and row["path"] != "WORK_LOG.md"]
    if missing:
        lines += [f"以下 {len(missing)} 个文件缺少逐项适配说明。", "",
                  *[f"- {_code(path)}" for path in missing[:6]], ""]
        if len(missing) > 6:
            lines += ["完整文件清单见[逐文件变更](../changes.md)。", ""]
    return lines


def _loss_section(payload):
    comp = payload["comparison"]
    samples = payload["comparison_rows"]
    passed = sum(row["passed"] for row in samples)
    rows = {(r["step"], r["rank"]): r for r in samples}
    step, rank = comp["worst_step_rank"]
    limit = "小于等于" if comp["inclusive"] else "严格小于"

    def show(value):
        return format(Decimal(value), ".8g")

    selection = "每步展示绝对差最大的 rank。" if len(payload["comparison_by_step"]) <= 10 else "仅展示全程差异最大的位置。"
    if max(comp["base_repetitions"], comp["target_repetitions"]) > 1:
        selection += "多次运行时展示最小值至最大值。"
    lines = [
        f"### Loss 对比（{_text(comp['metric'])}）", "",
        f"每个位置的绝对差要求{limit} {_text(comp['atol'])}。**{passed}/{len(samples)} 个位置通过**，"
        f"最大绝对差为 **{show(comp['max_absolute_difference_decimal'])}**，出现在 step {step}、rank {rank}。",
        "",
        selection + "表中数值保留最多 8 位有效数字，判定使用原始精度。",
        "",
        "| Step | Rank | 参考代码库 | LoongForge | 绝对差 |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]

    def span(row, side):
        low, high = row[side + "_min"], row[side + "_max"]
        return show(low) if low == high else f"{show(low)} 至 {show(high)}"

    steps = payload["comparison_by_step"]
    visible = steps if len(steps) <= 10 else [r for r in steps if r["step"] == step]
    for info in visible:
        row = rows[info["step"], info["worst_rank"]]
        lines.append(f"| {row['step']} | {row['rank']} | {span(row, 'base')} | "
                     f"{span(row, 'target')} | {show(row['absolute_difference'])} |")
    lines += ["", "[全部位置的 Loss 数据](loss-comparison.csv) · [Loss 对比图](loss-comparison.svg)", ""]
    return lines


def _log_performance(timing, *, compact):
    runs, batch = timing["runs"], timing["global_batch"]
    steps = len(runs[0]["base"]["seconds"])
    if compact:
        return [f"- 性能日志覆盖 {len(runs)} 轮 × {steps} 步。详见适配报告，稳态性能和峰值显存未验证。"]
    lines = [
        f"每步处理 {batch} 条样本。用样本数除以单步耗时，得到全局吞吐量（样本/秒）。"
        "保留首步，步号与 Loss 表一致。耗时变化以参考代码库为基准，负值表示 LoongForge 用时更短。",
        "",
        "| 轮次 | Step | 参考耗时 (s) | LoongForge 耗时 (s) | 耗时变化 | 参考吞吐 | LoongForge 吞吐 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for n, pair in enumerate(runs, 1):
        base, target = pair["base"]["seconds"], pair["target"]["seconds"]
        for step, (a, b) in enumerate(zip(base, target, strict=True)):
            if steps * len(runs) > 12 and (n != 1 or step not in (0, steps - 1)):
                continue
            lines.append(f"| {n} | {step} | {a:.4f} | {b:.4f} | {(b/a-1)*100:+.2f}% | "
                         f"{batch/a:.3f} | {batch/b:.3f} |")
    if steps * len(runs) > 12:
        lines += ["", "仅展示第一轮首尾两步，逐轮记录见报告 JSON。"]
    lines += [
        "",
        f"数据来自训练日志（第一轮为 {_code(runs[0]['base']['path'])} 和 "
        f"{_code(runs[0]['target']['path'])}）。不使用含保存权重等开销的任务总时长。",
        "",
        "**仅作逐步观测。** 两侧的预热和计时范围尚未核实，无法据此判断稳态性能。逐卡峰值显存缺少可比数据。",
    ]
    return lines


def report_markdown(payload: dict[str, Any]) -> str:
    """Three reader-facing sections. Full audit records stay in the JSON and manifest."""
    metadata = payload.get("metadata") or {}
    status, comp = payload["status"], payload["comparison"]
    training = payload["inputs"]["training"]
    blocked = status["state"] == "BLOCKED"
    lines = [
        f"# {_text(payload['title'])}", "",
        f"**归档训练数值对比{'通过' if comp['passed'] else '未通过'}。** "
        + ("当前补丁尚未满足交付条件。" if blocked else "归档交付检查通过。")
        + "本次回放未重新训练。", "",
        "## 1. 参考资料", "",
        *_reference_material(payload["inputs"]), "",
    ]
    if metadata.get("summary"):
        lines += [_text(metadata["summary"]), ""]
    lines += [
        "## 2. 适配详情", "", *_adaptation_details(payload),
        "## 3. 对比测试", "",
        f"参考代码库运行 {comp['base_repetitions']} 次，LoongForge 运行 {comp['target_repetitions']} 次。"
        f"每次 {payload['task']['steps']} 步，{training['world_size']} 个训练进程（rank），"
        f"{_text(training['precision']).upper()}，每卡微批 {training['micro_batch_size']}，"
        f"梯度累积 {training['gradient_accumulation_steps']}，随机种子 {training['seed']}。", "",
    ]
    tests = (metadata.get("verification") or {}).get("tests") or []
    if tests:
        lines += ["候选检查（随附记录）　" + "、".join(
            f"{_text(t['name'])} {_text(t.get('status', '未标记'))}" for t in tests), ""]
    lines += [*_loss_section(payload), "### 训练性能", "", *_performance(payload), ""]
    if metadata.get("limitations"):
        lines += ["### 结果适用范围", "", *_bullets(metadata["limitations"]), ""]
    if blocked:
        lines += ["交付阻塞的原因和处理项见[变更清单](../changes.md)。", ""]
    lines += ["[审计与复现详情](adaptation-report.json) · [证据清单](../evidence/manifest.json)", ""]
    return "\n".join(lines)


def changes_markdown(payload: dict[str, Any]) -> str:
    patch = payload["patch"]
    metadata = payload.get("metadata") or {}
    lines = [
        f"# {_text(payload['task']['task_id'])}候选变更",
        "",
        f"候选补丁 {_code(patch['sha256'])}，{len(patch['files'])} 个文件，"
        f"+{patch['insertions']} / -{patch['deletions']}。",
        "",
        "## 参考代码与本次变更",
        "",
        *_change_map(metadata),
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
            "## 训练性能对比",
            "",
            *_performance(payload),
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
    changes = migration.get("changes") or []
    what_changed = [f"{r['source']} → {r['target']} • {r['change']}" for r in changes]
    what_changed.extend(migration.get("notes") or [])
    refs = [f"{r['label']} ({r.get('path') or r.get('url')})" for r in metadata.get("references") or []]
    if changes:
        refs = list(dict.fromkeys(r["source"] for r in changes))
    reference = "、".join(refs) or "未单独提供源码引用"
    if len(reference) > 360:
        reference = reference[:357] + "..."
    files = [
        f"- `{item['path']}`（+{item['added']} / -{item['removed']}）"
        for item in patch["files"][:4]
    ]
    if len(patch["files"]) > 4:
        files.append(f"- 另有 {len(patch['files']) - 4} 个文件。")
    tradeoffs = [
        f"- `{row['code']}` — {' '.join(str(row['message']).split())}"
        for row in blockers[:4]
    ]
    if len(blockers) > 4:
        tradeoffs.append(f"- 另有 {len(blockers) - 4} 个阻止项。")
    if not tradeoffs:
        tradeoffs = ["- 没有阻止项。"]
    tests = (metadata.get("verification") or {}).get("tests") or []
    test_list = "、".join(f"{item['name']} ({item.get('status', '未标记')})" for item in tests)
    comp = payload["comparison"]
    step, rank = comp["worst_step_rank"]
    verification = [
        f"- 候选测试（元数据）{_text(test_list[:320])}{'…' if len(test_list) > 320 else ''}。"
        if tests else "- 元数据未提供候选测试记录。",
        f"- 归档 {_text(comp['metric'])} 对比 {'PASS' if comp['passed'] else 'FAIL'}，"
        f"{comp['pairs']} 个位置，最大绝对差 {comp['max_absolute_difference_decimal']}"
        f"（step {step} / rank {rank}），规则 {_code(_rule(comp))}。",
        *_performance(payload, compact=True),
        "- [完整变更和测试](changes.md) · [逐项对比](report/loss-comparison.csv) · "
        "[适配报告](report/adaptation-report.md)",
    ]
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
        f"- 参考代码及资料 — {_text(reference)}。",
        *_bullets(what_changed[:4], "- 未提供迁移说明，变更范围见补丁。"),
        *([f"- 另有 {len(what_changed) - 4} 项，详见 changes.md。"] if len(what_changed) > 4 else []),
        "",
        "## Scope",
        f"- 候选补丁 {len(patch['files'])} 个文件，+{patch['insertions']} / -{patch['deletions']}。",
        f"- SHA-256：`{patch['sha256']}`。",
        "## Tradeoffs",
        *tradeoffs,
        "## Blast Radius",
        *files,
        "",
        "## Verification",
        *verification,
    ]
    if len(lines) > 40:
        raise ValueError("generated PR description exceeds 40 lines")
    return "\n".join(lines).rstrip() + "\n"
