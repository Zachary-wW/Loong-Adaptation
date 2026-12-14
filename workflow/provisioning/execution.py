"""Read-only Linux readiness checks for an operator-provisioned adapter.

Workflow imports ``load_manifest`` to reject malformed role declarations, and
the runnable TARGET bridge calls ``check_readiness`` inside the externally
started launch-role process. Neither helper starts or confines a process.
These metadata checks do not establish isolation or authorize a formal result.
"""

import stat
import sys
import json
from dataclasses import dataclass
from pathlib import Path

from task.preflight import sha256_file
from task.schema import fields, integer, require, text


MANIFEST_VERSION = "1"
ISOLATION = "externally-provisioned-linux-v1"


class ExecutionNotReady(RuntimeError):
    """The local process or provisioned boundary could not be verified."""


@dataclass(frozen=True)
class Role:
    uid: int
    gid: int
    directory: Path


@dataclass(frozen=True)
class Provisioning:
    operator_uid: int
    candidate: Role
    launch: Role
    collector: Role
    judge: Role
    launcher: Path
    isolation: str = ISOLATION
    launcher_sha256: str | None = None


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ExecutionNotReady(reason)


def load_manifest(path: Path) -> Provisioning:
    """Parse the operator's role declaration.

    This validates syntax and distinct identities only. ``check_readiness``
    remains the runtime check for the process and protected path metadata.
    """
    try:
        document = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise ExecutionNotReady(f"cannot read execution provisioning: {exc}") from exc
    try:
        fields(document, "execution provisioning",
               ("schema_version", "isolation", "operator_uid", "roles", "launcher"),
               ("launcher_sha256",))
        require(document["schema_version"] == MANIFEST_VERSION,
                "unsupported execution provisioning schema_version")
        require(document["isolation"] == ISOLATION,
                f"execution isolation must be {ISOLATION}")
        operator = integer(document["operator_uid"], "execution provisioning operator_uid")
        raw_roles = document["roles"]
        fields(raw_roles, "execution provisioning roles",
               ("candidate", "launch", "collector", "judge"))
        roles = {}
        for name in ("candidate", "launch", "collector", "judge"):
            value = raw_roles[name]
            fields(value, f"execution provisioning roles.{name}",
                   ("uid", "gid", "directory"))
            directory = Path(text(value["directory"], f"roles.{name}.directory"))
            require(directory.is_absolute() and directory.resolve() == directory,
                    f"roles.{name}.directory must be canonical and absolute")
            roles[name] = Role(integer(value["uid"], f"roles.{name}.uid", 1),
                               integer(value["gid"], f"roles.{name}.gid", 1),
                               directory)
        launcher = Path(text(document["launcher"], "execution provisioning launcher"))
        require(launcher.is_absolute() and launcher.resolve() == launcher,
                "execution provisioning launcher must be canonical and absolute")
        require(operator not in {role.uid for role in roles.values()},
                "operator UID must be distinct from execution roles")
        require(len({role.uid for role in roles.values()}) == len(roles),
                "execution roles require distinct UIDs")
        require(len({role.gid for role in roles.values()}) == len(roles),
                "execution roles require distinct GIDs")
        if "launcher_sha256" in document:
            expected = text(document["launcher_sha256"], "launcher_sha256")
            require(len(expected) == 64 and set(expected) <= set("0123456789abcdef"),
                    "invalid launcher_sha256")
        return Provisioning(operator, launcher=launcher, launcher_sha256=document.get("launcher_sha256"),
                            isolation=document["isolation"], **roles)
    except Exception as exc:
        if isinstance(exc, ExecutionNotReady):
            raise
        raise ExecutionNotReady(f"invalid execution provisioning: {exc}") from exc


def _check_process(status: str, role: Role, *, candidate: bool) -> None:
    fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
    for key, expected in (("Uid", role.uid), ("Gid", role.gid)):
        _require(fields.get(key, "").split() == [str(expected)] * 4,
                 f"local process {key} does not match its provisioned role")
    _require("Groups" in fields and set(fields["Groups"].split()) <= {str(role.gid)},
             "local process has unprovisioned supplementary groups")
    for key in ("CapInh", "CapPrm", "CapEff", "CapAmb"):
        value = fields.get(key, "").strip()
        _require(bool(value) and set(value) == {"0"}, f"local process {key} is not zero")
    if candidate:
        _require(fields.get("NoNewPrivs", "").strip() == "1", "candidate process requires no_new_privs")


def _path_chain(path: Path, operator_uid: int):
    _require(isinstance(path, Path) and path.is_absolute() and path.anchor == "/"
             and path != Path("/") and ".." not in path.parts and "\x00" not in str(path),
             "provisioned paths must be absolute and canonical")
    for parent in reversed(path.parents):
        info = parent.lstat()
        _require(stat.S_ISDIR(info.st_mode) and info.st_uid in (0, operator_uid)
                 and not info.st_mode & 0o022, f"unprotected provisioned ancestor: {parent}")
    return path.lstat()


def check_readiness(provisioning: Provisioning, *, process_role: str) -> None:
    """Check this Linux thread and the fixed role layout; return no authority.

    Requires trusted procfs, mounts, and stable operator-managed ancestors.
    Runtime must verify actual child confinement, credential and descriptor
    handling, and the integrity of the launcher and its dependencies. These
    metadata checks do not prove those properties.
    """
    _require(sys.platform == "linux", "trusted execution readiness requires Linux")
    _require(isinstance(provisioning, Provisioning), "trusted Runtime provisioning is required")
    roles = {name: getattr(provisioning, name) for name in ("candidate", "launch", "collector", "judge")}
    _require(isinstance(process_role, str) and process_role in roles, "unknown execution role")
    _require(all(isinstance(role, Role) for role in roles.values()), "all four roles must be provisioned")
    operator = provisioning.operator_uid
    uids, gids = [role.uid for role in roles.values()], [role.gid for role in roles.values()]
    _require(type(operator) is int and operator >= 0
             and all(type(value) is int and value > 0 for value in uids + gids)
             and len(set(uids)) == len(roles) and operator not in uids and len(set(gids)) == len(roles),
             "execution requires distinct non-root role UIDs and GIDs and a separate operator UID")
    try:
        status = Path("/proc/thread-self/status").read_text(encoding="ascii")
        _check_process(status, roles[process_role], candidate=process_role == "candidate")
        for name, role in roles.items():
            info = _path_chain(role.directory, operator)
            _require(stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700
                     and (info.st_uid, info.st_gid) == (role.uid, role.gid),
                     f"{name} role directory is not private and role-owned")
        info = _path_chain(provisioning.launcher, operator)
        _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and stat.S_IMODE(info.st_mode) in (0o550, 0o750)
                 and (info.st_uid, info.st_gid) == (operator, provisioning.launch.gid),
                 "launcher must be an operator-owned executable with access restricted to the launch group")
        if provisioning.launcher_sha256 is not None and process_role == "launch":
            _require(sha256_file(provisioning.launcher) == provisioning.launcher_sha256,
                     "launcher digest changed")
    except (OSError, UnicodeError) as exc:
        raise ExecutionNotReady(f"cannot inspect execution boundary: {exc}") from exc


def clawo_candidate_launcher(provisioning: Provisioning) -> dict[str, list[str]]:
    """Build a Clawo 8.6.0 Goal field, not a verifier or run-level contract.

    Clawo appends engine argv. The operator's wrapper must already be bound to
    candidate-only execution, regardless of that argv. Never apply this field
    to a Judge command or expose Clawo's full-control token to a candidate.
    The caller must verify the server and engine honor the wrapper on every
    launch path before using this fragment; this helper cannot verify that.
    """
    check_readiness(provisioning, process_role="launch")
    return {"launcher": [str(provisioning.launcher)]}
