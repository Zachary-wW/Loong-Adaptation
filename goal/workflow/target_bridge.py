"""Validate the externally provisioned bridge used to run formal TARGET jobs."""

import os
from pathlib import Path

from task.preflight import sha256_file
from task.schema import canonical, fields, integer, require, text

from goal.workflow.io import safe, sha
from goal.workflow.provisioning import execution


PROTOCOL = "1"
ISOLATION = execution.ISOLATION


def _path(value, name, *, directory=False):
    path = Path(text(value, name))
    require(path.is_absolute() and path.resolve(strict=True) == path,
            f"{name} must be a canonical absolute path")
    require(path.is_dir() if directory else path.is_file(),
            f"{name} must be a {'directory' if directory else 'file'}")
    return path


def _command(argv, files):
    require(isinstance(argv, list) and argv and all(
        isinstance(item, str) and item and "\x00" not in item for item in argv),
            "target bridge argv must be a nonempty string array")
    require(isinstance(files, list) and all(isinstance(item, str) for item in files),
            "target bridge files must be a string array")
    executable = _path(argv[0], "target bridge executable")
    bound = [_path(item, "target bridge dependency") for item in files]
    argv_files = []
    for item in argv[1:]:
        value = item.split("=", 1)[1] if item.startswith("--") and "=" in item else item
        candidate = Path(value)
        if candidate.is_absolute():
            if candidate.exists():
                require(candidate.resolve(strict=True) == candidate
                        and (candidate.is_file() or candidate.is_dir()),
                        "target bridge argv path is not canonical")
                if candidate.is_file():
                    argv_files.append(candidate)
        elif candidate.exists() or "/" in value:
            require(False, "target bridge argv paths must be absolute")
    return executable, {
        str(path): sha256_file(path)
        for path in [executable, *bound, *argv_files]
    }


def provisioning(path):
    """Read the operator-owned role manifest without treating it as a sandbox."""
    source = safe(Path(path))
    try:
        manifest = execution.load_manifest(source)
    except execution.ExecutionNotReady as exc:
        require(False, str(exc))
    launcher = _path(str(manifest.launcher), "execution provisioning launcher")
    launcher_digest = manifest.launcher_sha256
    if launcher_digest is None or os.access(launcher, os.R_OK):
        actual = sha256_file(launcher)
        require(launcher_digest in (None, actual), "launcher digest changed")
        launcher_digest = actual
    roles = {
        name: {"uid": getattr(manifest, name).uid, "gid": getattr(manifest, name).gid,
               "directory": str(getattr(manifest, name).directory)}
        for name in ("candidate", "launch", "collector", "judge")
    }
    return {
        "schema_version": PROTOCOL,
        "isolation": ISOLATION,
        "operator_uid": manifest.operator_uid,
        "roles": roles,
        "launcher": str(launcher),
        "launcher_sha256": launcher_digest,
        "sha256": sha(source.read_bytes()),
    }


def configure(value):
    """Validate and freeze the bridge configuration before any Clawo submission."""
    fields(value, "target_bridge", ("argv", "provisioning", "evidence_root"),
           ("files", "timeout_seconds", "transport", "protocol"))
    protocol = value.get("protocol", "1")
    require(protocol in ("1", "2"), "unsupported TARGET bridge protocol")
    transport = value.get("transport", "path")
    require(transport in ("path", "stdio"), "invalid target bridge transport")
    executable, files = _command(value["argv"], value.get("files", []))
    source = _path(value["provisioning"], "target_bridge.provisioning")
    manifest = provisioning(source)
    root = _path(value["evidence_root"], "target_bridge.evidence_root", directory=True)
    info = root.stat()
    require(info.st_uid == os.geteuid() and not info.st_mode & 0o022,
            "target bridge evidence root must be protected")
    timeout = integer(value.get("timeout_seconds", 30),
                      "target_bridge.timeout_seconds", 1)
    result = {
        "protocol": protocol,
        "transport": transport,
        "argv": value["argv"],
        "files": files,
        "provisioning": str(source),
        "provisioning_digest": manifest["sha256"],
        "isolation": manifest,
        "evidence_root": str(root),
        "timeout_seconds": timeout,
    }
    result["digest"] = sha(canonical(result))
    return result


def verify(binding):
    """Revalidate the frozen bridge binding without invoking external code."""
    value = binding.get("target_bridge")
    require(isinstance(value, dict), "formal Workflow lacks a trusted TARGET bridge")
    normalized = configure({
        "protocol": value.get("protocol"),
        "argv": value.get("argv"),
        "transport": value.get("transport"),
        "files": list((value.get("files") or {}).keys()),
        "provisioning": value.get("provisioning"),
        "evidence_root": value.get("evidence_root"),
        "timeout_seconds": value.get("timeout_seconds"),
    })
    require(value == normalized and normalized["digest"] == value.get("digest"),
            "target bridge configuration changed")
    return normalized
