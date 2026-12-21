"""Shared, dependency-free checks for Task, Judge and offline delivery."""

LAUNCHER = "launcher-v1"


def matches_invocation(record: dict, invocation: object, check: str, ordinal: int) -> bool:
    """Check the bound launcher without resolving archived paths or running code."""
    if not isinstance(invocation, dict):
        return False
    argv = invocation.get("argv", [])
    if not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv):
        return False
    sandbox = record["sandbox"]
    if "protocol" not in sandbox:
        # Legacy archives may have minimal invocation records.
        return argv[1:2] != ["--protocol"]
    if (sandbox["protocol"] != LAUNCHER or argv[:3] != [sandbox["path"], "--protocol", LAUNCHER]
            or type(invocation.get("exit_code")) is not int or invocation["exit_code"] != 0
            or "error" not in invocation or invocation["error"] is not None):
        return False
    gpu = record["gpu"]
    pairs = [[index, uid] for index, uid in zip(gpu["visible_devices"], gpu["selected_uuids"], strict=True)]
    return (argv[3:13:2] == ["--python", "--collector", "--snapshot", "--contract", "--output-dir"]
            and argv[6] == record["collector"]["path"]
            and [argv[i + 1:i + 3] for i, arg in enumerate(argv) if arg == "--gpu"] == pairs
            and argv[-6:-3] == ["--check-id", check, "--attempt-id"]
            and argv[-2:] == ["--repetition", str(ordinal)])
