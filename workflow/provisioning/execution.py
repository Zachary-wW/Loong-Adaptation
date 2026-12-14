"""Experimental read-only Linux readiness checks for an operator-provisioned adapter.

Only trusted Runtime code may supply provisioning or select its own role. This
module does not start processes, establish isolation, or authorize formal runs.
The formal Workflow CLI does not import it. Keep it for diagnostics only.
"""

import stat
import sys
from dataclasses import dataclass
from pathlib import Path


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


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ExecutionNotReady(reason)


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
