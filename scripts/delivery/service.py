"""Build and atomically publish a portable evidence delivery."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import render
from .errors import DeliveryError
from .evidence import (
    CHECKS,
    FINAL,
    JudgeEvidence,
    compare_losses,
    comparison_payload,
    load_baseline,
    load_frozen,
    load_judge,
    load_target,
    parse_now,
)
from .io import (
    canonical,
    digest,
    ensure_absent,
    ensure_outside,
    identity,
    read_bytes,
    require,
    sha256,
)
from .linkage import apply_and_fingerprint, tree_files
from .patch import inspect_patch
from .performance import compare_performance
from .snapshot import verify_snapshot
from .sources import EvidenceSources, from_bundle, from_explicit, load_metadata, snapshot_changes
from .timing import log_timing


def _metadata_defaults(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": payload["task"]["task_id"] + " 模型适配交付",
        "summary": (
            "本报告离线重放归档训练证据，不执行证据包中的代码，也不重新启动训练。"
            "历史回执通过不代表当前工作树已经重新验收。"
        ),
        "migration": {"status": "not_supplied", "notes": ["未提供迁移说明。"]},
        "history": [],
        "limitations": [],
        "references": [],
        "reproduction": {
            "prerequisites": [
                "准备与冻结记录匹配的源码、资产、Python 环境和隔离条件。",
                "为每次运行创建新的目录，并核对训练契约与 GPU 预算。",
            ],
            "steps": [
                "取得与候选指纹一致的完整源码快照，并确认该快照可由交付补丁得到。",
                "在受保护环境中重新生成 BASE、TARGET 与 Judge 证据。",
                "只有当前候选上的四项检查及 Final Contract 全部通过后，才可主张当前验收。",
            ],
            "commands": [],
            "warnings": [
                "本交付只回放归档字节与摘要，不证明当前补丁已绑定到历史候选。",
                "不得把 CPU 夹具或历史日志当作当前 GPU、TARGET 或正式验收结果。",
            ],
        },
        "verification": {"tests": []},
    }


def _clean_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metadata.items() if not key.startswith("_")}


def _label(path: Path, sources: EvidenceSources) -> str:
    resolved = path.resolve(strict=False)
    if sources.bundle is not None:
        try:
            return "bundle/" + resolved.relative_to(sources.bundle).as_posix()
        except ValueError:
            pass
    for name, root in (
        ("frozen", sources.frozen),
        ("target", sources.target),
        ("judge-run", sources.judge_run),
        ("baseline", sources.baseline),
        ("candidate-snapshot", sources.snapshot),
    ):
        if root is None:
            continue
        try:
            return name + "/" + resolved.relative_to(root).as_posix()
        except ValueError:
            pass
    if resolved == sources.patch.resolve(strict=False):
        return "candidate.patch"
    if sources.metadata is not None and resolved == sources.metadata.resolve(strict=False):
        return "metadata.json"
    return resolved.name


def _source_manifest(paths: list[Path], sources: EvidenceSources) -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.exists() or not path.is_file():
            continue
        resolved = path.resolve(strict=True)
        data = read_bytes(resolved, maximum=64 * 1024 * 1024)
        label = _label(resolved, sources)
        current = identity(data)
        if label in rows:
            require(
                {key: rows[label][key] for key in ("sha256", "size")} == current,
                f"source identity changed while manifesting: {label}",
            )
            continue
        rows[label] = {**current, "path": label}
    return [rows[key] for key in sorted(rows)]


def _reference_rows(
    metadata: dict[str, Any],
    sources: EvidenceSources,
    blockers: list[dict[str, Any]],
    touched: list[Path],
) -> None:
    references = metadata.get("references") or []
    base = sources.bundle if sources.bundle is not None else (
        sources.metadata.parent if sources.metadata is not None else Path.cwd()
    )
    for index, reference in enumerate(references):
        if "path" not in reference:
            continue
        path = base / reference["path"]
        if not path.exists() or not path.is_file() or path.is_symlink():
            blockers.append(
                {
                    "code": "reference_unavailable",
                    "message": f"元数据引用不存在或不是普通文件: {reference['path']}",
                }
            )
            continue
        data = read_bytes(path)
        if "sha256" in reference:
            actual = __import__("hashlib").sha256(data).hexdigest()
            if actual != reference["sha256"]:
                blockers.append(
                    {
                        "code": "reference_digest_mismatch",
                        "message": f"元数据引用摘要不匹配: {reference['path']}",
                    }
                )
        touched.append(path)


def _verification_blockers(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for index, item in enumerate(((metadata.get("verification") or {}).get("tests") or []), 1):
        status = str(item.get("status", "")).upper()
        if status not in {"PASS", "PASSED", "OK"}:
            result.append(
                {
                    "code": "verification_not_passed",
                    "message": f"补充验证 {index} 未标记为 PASS: {item.get('name', 'unnamed')}",
                }
            )
    return result


def _snapshot_payload(
    sources: EvidenceSources,
    target: Any,
    judge: JudgeEvidence,
) -> dict[str, Any] | None:
    if sources.snapshot is None:
        return None
    value = verify_snapshot(
        sources.snapshot,
        target_fingerprint=target.record["candidate_fingerprint"],
        judge_snapshot=judge.record["current_candidate"]["snapshot_digest"],
    )
    return {
        "status": "PASS",
        "path": "candidate-snapshot",
        **value,
    }


def _linkage_payload(
    sources: EvidenceSources,
    patch: Any,
    snapshot: dict[str, Any] | None,
    baseline_digest: str | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if sources.baseline is None or snapshot is None or baseline_digest is None:
        missing = []
        if baseline_digest is None:
            missing.append("Judge baseline_snapshot_digest")
        if sources.baseline is None:
            missing.append("--baseline")
        if snapshot is None:
            missing.append("--snapshot")
        message = f"缺少 {' 和 '.join(missing)}，无法核对初始工作树和补丁结果。"
        return (
            {"status": "NOT_PROVEN", "basis": message},
            {"code": "patch_linkage_not_proven", "message": message},
        )
    if patch.blockers:
        message = "候选补丁未通过静态检查，未在初始工作树副本上验证补丁。"
        return (
            {"status": "NOT_PROVEN", "basis": message},
            {"code": "patch_linkage_not_proven", "message": message},
        )
    try:
        actual, normalized = apply_and_fingerprint(sources.baseline, patch.data, baseline_digest)
    except DeliveryError as exc:
        message = f"无法验证初始工作树与补丁结果（{exc}）"
        return (
            {"status": "NOT_PROVEN", "basis": message},
            {"code": "patch_linkage_not_proven", "message": message},
        )
    expected = snapshot["fingerprint"]
    if actual != expected or normalized != snapshot["normalized_digest"]:
        message = "补丁应用后的内容或可执行位与已验证候选快照不一致。"
        return (
            {
                "status": "MISMATCH",
                "basis": message,
                "result_fingerprint": actual,
                "snapshot_fingerprint": expected,
            },
            {"code": "patch_linkage_not_proven", "message": message},
        )
    basis = "已核对初始工作树摘要，补丁应用后的内容和可执行位与候选快照一致。"
    return (
        {
            "status": "PASS",
            "baseline_snapshot_digest": baseline_digest,
            "basis": basis,
            "result_fingerprint": actual,
            "snapshot_fingerprint": expected,
        },
        None,
    )


def _comparison_by_step(comparison: Any) -> list[dict[str, Any]]:
    result = []
    for step in sorted({row.step for row in comparison.rows}):
        rows = [row for row in comparison.rows if row.step == step]
        worst = max(rows, key=lambda row: (row.difference, -row.rank))
        result.append(
            {
                "step": step,
                "ranks": [row.rank for row in rows],
                "max_absolute_difference": str(worst.difference),
                "worst_rank": worst.rank,
                "passed": worst.difference <= comparison.atol
                if comparison.inclusive
                else worst.difference < comparison.atol,
            }
        )
    return result


def _freshness(now: datetime, judge: JudgeEvidence) -> dict[str, Any]:
    valid = datetime.fromtimestamp(judge.valid_until, tz=timezone.utc)
    stale = judge.stale(now)
    return {
        "status": "EXPIRED" if stale else "ACTIVE",
        "checked_at": now.astimezone(timezone.utc).isoformat(),
        "valid_until": valid.isoformat(),
        "valid_until_epoch": judge.valid_until,
        "active_attempts": {
            check: {
                "attempt_id": judge.record["attempts"][check]["attempt_id"],
                "valid_until": judge.record["attempts"][check]["valid_until"],
            }
            for check in (*CHECKS, FINAL)
        },
    }


def _report_inputs(task):
    # Keep host paths, launch environments and credentials out of the review.
    def describe(item, default):
        if isinstance(item, str):
            item = {"path": item}
        if not isinstance(item, dict):
            item = {}
        return {"name": Path(str(item.get("path", ""))).name or default,
                "version": str(item.get("version") or "")}

    roots = task.get("base_paths") or []
    entries = roots.items() if isinstance(roots, dict) else enumerate(roots)
    training = task["training"]
    return {
        "model": task.get("model") or task["task_id"],
        "sources": [describe(item, str(key)) for key, item in entries],
        "assets": {key: describe(value, key) for key, value in (task.get("assets") or {}).items()},
        "landing_dir": task.get("landing_dir"),
        "training": {key: training[key] for key in (
            "precision", "seed", "micro_batch_size", "gradient_accumulation_steps", "world_size"
        )},
    }


def _build_payload(
    sources: EvidenceSources,
    metadata_path: Path | None,
    now_value: str | None,
) -> tuple[dict[str, Any], bytes]:
    now = parse_now(now_value)
    metadata_path = metadata_path or sources.metadata
    metadata = load_metadata(metadata_path)
    frozen = load_baseline(load_frozen(sources.frozen))
    target = load_target(sources.target, frozen)
    comparison = compare_losses(frozen.baseline_runs, target.metrics, frozen.contract)
    require(comparison.passed, "replayed strict numeric comparison failed")
    judge = load_judge(sources.judge_run, frozen, target, comparison, now)
    patch = inspect_patch(sources.patch, frozen.contract["write_paths"])
    snapshot = _snapshot_payload(sources, target, judge)
    patch_linkage, linkage_blocker = _linkage_payload(
        sources, patch, snapshot, judge.record.get("baseline_snapshot_digest"))

    touched = [*frozen.touched, *target.touched, *judge.touched, sources.patch]
    migration = metadata.get("migration") or {}
    if snapshot and not migration.get("changes"):
        rows = snapshot_changes(sources.snapshot, touched)
        if rows:
            metadata["migration"] = {**migration, "changes": rows}
    paths = {item.path for item in patch.files}
    for row in (metadata.get("migration") or {}).get("changes", []):
        for path in [row["target"], *row.get("related_files", [])]:
            require(path in paths, f"migration target absent from patch: {path}")
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    if frozen.missing_artifacts:
        blockers.append(
            {
                "code": "frozen_artifacts_unavailable",
                "message": (
                    f"冻结清单中有 {len(frozen.missing_artifacts)} 个文件不在归档包内，"
                    "无法重放完整 BASE 输入。"
                ),
                "sample": frozen.missing_artifacts[:12],
            }
        )
    if frozen.unexpected_artifacts:
        warnings.append(
            {
                "code": "unexpected_frozen_files",
                "message": f"冻结目录含 {len(frozen.unexpected_artifacts)} 个不在清单内的文件。",
                "sample": frozen.unexpected_artifacts[:12],
            }
        )
    if target.external_missing:
        blockers.append(
            {
                "code": "target_external_source_unavailable",
                "message": "TARGET 绑定的外部采集器或沙箱源码当前不可读取，无法独立复验其摘要。",
                "items": [Path(item).name for item in target.external_missing],
            }
        )
    if judge.external_missing:
        blockers.append(
            {
                "code": "judge_external_source_unavailable",
                "message": "Judge 运行绑定的外部源码当前不可读取。",
                "items": judge.external_missing,
            }
        )
    for message in patch.blockers:
        blockers.append({"code": "patch_check", "message": message})
    if judge.stale(now):
        blockers.append(
            {
                "code": "receipt_attempt_expired",
                "message": "当前活动回执已过期，不能作为当前交付的有效尝试。",
            }
        )
    _reference_rows(metadata, sources, blockers, touched)
    blockers.extend(_verification_blockers(metadata))
    if metadata_path is not None:
        touched.append(metadata_path)
    if snapshot is None:
        blockers.append(
            {
                "code": "candidate_snapshot_unavailable",
                "message": "未提供候选快照，无法重算候选指纹或 Judge 快照摘要。",
            }
        )
    if linkage_blocker is not None:
        blockers.append(linkage_blocker)
    if (
        sources.baseline is not None
        and snapshot is not None
        and patch_linkage["status"] in {"PASS", "MISMATCH"}
    ):
        touched.extend(tree_files(sources.baseline, "baseline"))
        touched.extend(tree_files(sources.snapshot, "candidate snapshot"))
    if frozen.record.get("workflow", {}).get("digest") is None:
        warnings.append(
            {
                "code": "workflow_digest_deferred",
                "message": "冻结记录中的 Workflow 摘要为 deferred，历史执行编排未被内容摘要绑定。",
            }
        )
    if not (metadata.get("verification") or {}).get("tests"):
        warnings.append(
            {
                "code": "supplemental_verification_missing",
                "message": "元数据没有提供当前 CPU/静态检查结果，历史回执不能代替本次实现验证。",
            }
        )
    blockers = _dedupe_records(blockers)
    warnings = _dedupe_records(warnings)

    state = "READY" if not blockers else "BLOCKED"
    defaults = _metadata_defaults({"task": {"task_id": frozen.contract["task_id"]}})
    output_metadata = metadata or defaults
    status = {
        "publication": "PUBLISHED",
        "state": state,
        "ready": state == "READY",
        "historical_acceptance": {
            "status": "PASS",
            "basis": "归档目标记录、数值比较和活动 Judge 回执链逐字重放通过",
        },
        "current_acceptance": {
            "status": "NOT_PROVEN",
            "basis": (
                "回放不会执行训练，也没有足够的当前候选与实时环境绑定。"
                "历史 PASS 不是新的正式验收。"
            ),
        },
        "archive_integrity": "PASS",
        "freshness": _freshness(now, judge),
        "patch_linkage": patch_linkage,
        "candidate_snapshot": snapshot or {"status": "NOT_PROVIDED"},
    }
    receipts = {
        check: {
            "path": judge.receipts[check].relative,
            "status": judge.receipts[check].body["status"],
            "attempt_id": judge.receipts[check].body["attempt_id"],
            "body_sha256": judge.receipts[check].body_sha256,
            "receipt_sha256": identity(read_bytes(judge.receipts[check].path))["sha256"],
            "formal_acceptance": judge.receipts[check].body["formal_acceptance"],
        }
        for check in (*CHECKS, FINAL)
    }
    evidence = {
        "task_id": frozen.contract["task_id"],
        "run_id": judge.record["run_id"],
        "candidate_id": target.record["candidate_id"],
        "candidate_fingerprint": target.record["candidate_fingerprint"],
        "contract_digest": frozen.record["contract_digest"],
        "freeze_digest": frozen.record_sha256,
        "base_assets_digest": frozen.record["base_assets_digest"],
        "env_launch_digest": frozen.record["env_launch_digest"],
        "target_record_sha256": target.record_sha256,
        "judge_run_sha256": judge.record_sha256,
        "judge_run_binding_digest": judge.run_binding_digest,
        "judge_digest": judge.record["judge_digest"],
        "workflow_digest": judge.record["workflow_digest"],
        "candidate_digest": next(iter(judge.receipts.values())).body["candidate_digest"],
        "frozen_declared_artifacts": len(frozen.record["artifacts"]),
        "frozen_missing_artifacts": frozen.missing_artifacts,
        "target_artifacts": len(target.record["artifacts"]),
        "receipts": receipts,
    }
    payload = {
        "schema_version": "1",
        "generated_at": now.astimezone(timezone.utc).isoformat(),
        "title": output_metadata.get("title") or frozen.contract["task_id"] + " 模型适配交付",
        "summary": output_metadata.get("summary") or defaults["summary"],
        "status": status,
        "task": {
            "task_id": frozen.contract["task_id"],
            "scope": frozen.contract["scope"],
            "evidence_kind": frozen.contract["evidence_kind"],
            "world_size": frozen.contract["world_size"],
            "steps": frozen.contract["steps"],
            "start_step": frozen.contract["start_step"],
            "write_paths": frozen.contract["write_paths"],
        },
        "evidence": evidence,
        "inputs": _report_inputs(frozen.task),
        "log_timing": log_timing(frozen, target, touched),
        "performance": compare_performance(metadata, evidence, frozen.contract["training"]),
        "comparison": comparison_payload(comparison),
        "comparison_by_step": _comparison_by_step(comparison),
        "comparison_rows": [
            {
                "step": row.step,
                "rank": row.rank,
                "base_values": [str(value) for value in row.base],
                "target_values": [str(value) for value in row.target],
                "base_min": str(row.base_min),
                "base_max": str(row.base_max),
                "target_min": str(row.target_min),
                "target_max": str(row.target_max),
                "absolute_difference": str(row.difference),
                "passed": (
                    row.difference <= comparison.atol
                    if comparison.inclusive
                    else row.difference < comparison.atol
                ),
            }
            for row in comparison.rows
        ],
        "patch": {
            "sha256": patch.sha256,
            "size": len(patch.data),
            "files": [
                {
                    "path": item.path,
                    "new_file": item.new_file,
                    "deleted_file": item.deleted_file,
                    "added": item.added,
                    "removed": item.removed,
                }
                for item in patch.files
            ],
            "insertions": patch.insertions,
            "deletions": patch.deletions,
            "blockers": patch.blockers,
            "warnings": patch.warnings,
            "absolute_paths": patch.absolute_paths,
            "secret_findings": patch.secrets,
        },
        "metadata": _clean_metadata(metadata),
        "blockers": blockers,
        "warnings": warnings,
        "sources": _source_manifest(touched, sources),
        "reproduction": {
            "safe": True,
            "note": "回放只读取 JSON、YAML、JSONL、文本补丁和摘要，不导入、不执行证据包代码，也不调用训练或 GPU。",
            **(
                _clean_metadata(metadata).get("reproduction")
                or defaults["reproduction"]
            ),
        },
    }
    return payload, patch.data


def _dedupe_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    seen = set()
    for row in rows:
        key = digest(row)
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result


def _delivery_id(payload: dict[str, Any]) -> str:
    evidence = payload["evidence"]
    return digest(
        {
            "task_id": evidence["task_id"],
            "run_id": evidence["run_id"],
            "candidate_id": evidence["candidate_id"],
            "candidate_fingerprint": evidence["candidate_fingerprint"],
            "contract_digest": evidence["contract_digest"],
            "freeze_digest": evidence["freeze_digest"],
            "target_record_sha256": evidence["target_record_sha256"],
            "judge_run_sha256": evidence["judge_run_sha256"],
            "patch_sha256": payload["patch"]["sha256"],
        }
    )


def _write_tree(stage: Path, content: dict[str, bytes]) -> None:
    for relative, data in content.items():
        path = stage / relative
        require(stage == path or stage in path.parents, f"unsafe output path: {relative}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())


def _publish(output: Path, content: dict[str, bytes], roots: list[Path]) -> None:
    output = output.expanduser()
    if not output.is_absolute():
        output = Path.cwd() / output
    output = output.parent.resolve(strict=False) / output.name
    ensure_absent(output)
    ensure_outside(output, roots)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.delivery-", dir=output.parent))
    try:
        _write_tree(stage, content)
        require(not output.exists() and not output.is_symlink(), f"output appeared during publication: {output}")
        os.rename(stage, output)
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def _publish_payload(
    sources: EvidenceSources,
    output: Path,
    metadata_path: Path | None,
    now: str | None,
) -> dict[str, Any]:
    payload, patch_bytes = _build_payload(sources, metadata_path, now)
    delivery_id = _delivery_id(payload)
    payload["delivery_id"] = delivery_id
    content = {
        "report/adaptation-report.md": render.report_markdown(payload).encode("utf-8"),
        "report/adaptation-report.json": render.report_json(payload),
        "report/loss-comparison.csv": render.loss_csv(payload).encode("utf-8"),
        "report/loss-comparison.svg": render.loss_svg(payload).encode("utf-8"),
        "code/adaptation.patch": patch_bytes,
        "changes.md": render.changes_markdown(payload).encode("utf-8"),
        "pr-description.md": render.pr_description(payload).encode("utf-8"),
    }
    artifacts = [
        {"path": path, **identity(data)}
        for path, data in sorted(content.items())
    ]
    manifest = {
        "schema_version": "1",
        "generated_at": payload["generated_at"],
        "delivery_id": delivery_id,
        "status": payload["status"]["state"],
        "sources": payload["sources"],
        "source_set_sha256": digest(payload["sources"]),
        "artifacts": artifacts,
        "artifact_set_sha256": digest(artifacts),
        "self": {
            "path": "evidence/manifest.json",
            "note": "A file cannot hash itself. Verify artifact_set_sha256 and this file's external digest.",
        },
    }
    content["evidence/manifest.json"] = canonical(manifest)
    _publish(output, content, sources.roots())
    return {
        "output": str(output),
        "publication": "PUBLISHED",
        "status": payload["status"]["state"],
        "historical_acceptance": payload["status"]["historical_acceptance"],
        "current_acceptance": payload["status"]["current_acceptance"],
        "delivery_id": delivery_id,
        "blockers": payload["blockers"],
        "warnings": payload["warnings"],
    }


def replay(
    bundle: Path,
    output: Path,
    *,
    metadata: Path | None = None,
    now: str | None = None,
    snapshot: Path | None = None,
    baseline: Path | None = None,
) -> dict[str, Any]:
    sources = from_bundle(bundle)
    sources = replace(
        sources,
        metadata=metadata.resolve(strict=True) if metadata else sources.metadata,
        snapshot=snapshot.resolve(strict=True) if snapshot else sources.snapshot,
        baseline=baseline.resolve(strict=True) if baseline else sources.baseline,
    )
    return _publish_payload(sources, output, sources.metadata, now)


def export(
    frozen: Path,
    target: Path,
    judge_run: Path,
    patch: Path,
    output: Path,
    *,
    metadata: Path | None = None,
    now: str | None = None,
    snapshot: Path | None = None,
    baseline: Path | None = None,
) -> dict[str, Any]:
    sources = from_explicit(
        frozen,
        target,
        judge_run,
        patch,
        metadata=metadata,
        snapshot=snapshot,
        baseline=baseline,
    )
    return _publish_payload(sources, output, sources.metadata, now)
