"""Resolve mutable paths to content identities before any BASE process starts."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path, PurePosixPath

from task import TaskError
from task.schema import LAUNCH_PLACEHOLDERS, argument_fields, canonical, digest, require


def same_path(left, right):
    if left == right:
        return True
    try:
        return left.samefile(right)
    except (FileNotFoundError, NotADirectoryError):
        return False


def inside(path, root):
    # Existing ancestors also cover a not-yet-created leaf under a case alias.
    return any(same_path(parent, root) for parent in (path, *path.parents))


def overlaps(left, right):
    return inside(left, right) or inside(right, left)


def resolve(value, origin, *, exists=True):
    path = Path(value)
    if not path.is_absolute():
        path = origin / path
    try:
        resolved = path.resolve(strict=exists)
        # Path.resolve follows symlinks but preserves case aliases on macOS.
        # Persist the actual directory-entry spelling for every existing part.
        current = Path(resolved.anchor)
        for name in resolved.parts[1:]:
            candidate = current / name
            if candidate.exists():
                children = list(current.iterdir())
                exact = next((item for item in children if item.name == name), None)
                actual = exact or next((item for item in children if same_path(item, candidate)), None)
                require(actual is not None, f"path changed while resolving identity: {candidate}")
                candidate = actual
            current = candidate
        return current
    except (OSError, RuntimeError) as exc:
        raise TaskError(f"missing or invalid input path {path}: {exc}") from exc


def sha256_file(path):
    value = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                value.update(chunk)
    except OSError as exc:
        raise TaskError(f"cannot hash {path}: {exc}") from exc
    return value.hexdigest()


def fingerprint(path):
    """Hash file bytes or a sorted tree; .git metadata is not training input."""
    require(not path.is_symlink(), f"symlink input is not an immutable binding: {path}")
    if path.is_file():
        return sha256_file(path)
    require(path.is_dir(), f"input is not a regular file or directory: {path}")
    entries = []
    for root, dirs, files in os.walk(path, followlinks=False):
        dirs[:] = sorted(name for name in dirs if name.casefold() != ".git")
        for name in dirs + sorted(files):
            item = Path(root) / name
            require(not item.is_symlink(), f"symlink in immutable input: {item}")
            relative = item.relative_to(path).as_posix()
            if item.is_dir():
                entries.append([relative, "directory"])
            else:
                require(item.is_file(), f"non-regular input: {item}")
                entries.append([relative, "file", sha256_file(item)])
    require(any(entry[1] == "file" for entry in entries), f"empty input directory: {path}")
    return digest(sorted(entries))


def identity(binding, origin, name):
    path = resolve(binding["path"], origin)
    actual = fingerprint(path)
    require(binding.get("sha256") in (None, actual), f"digest mismatch for {name}: {path}")
    return {"path": str(path), "version": binding["version"], "sha256": actual}


def observe_environment(executable, name):
    require(executable.is_file() and os.access(executable, os.X_OK),
            f"missing or non-executable {name}.python: {executable}")
    program = (
        "import json,sys,sysconfig; print(json.dumps({"
        "'version':'.'.join(map(str,sys.version_info[:3])), 'runtime_version':sys.version,"
        "'executable':sys.executable, 'prefix':sys.prefix, 'base_prefix':sys.base_prefix,"
        "'exec_prefix':sys.exec_prefix, 'base_exec_prefix':sys.base_exec_prefix,"
        "'implementation':sys.implementation.name, 'cache_tag':sys.implementation.cache_tag,"
        "'platform':sys.platform, 'paths':sysconfig.get_paths()}))"
    )
    try:
        result = subprocess.run([str(executable), "-I", "-B", "-c", program],
                                env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
                                capture_output=True, text=True, timeout=10, check=True)
        observed = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise TaskError(f"cannot inspect {name}: {exc}") from exc
    return {"executable_sha256": sha256_file(executable),
            "resolved_executable": str(executable.resolve(strict=True)), "observed": observed}


def environment(value, origin, name):
    # Keep the lexical executable path: resolving a venv symlink changes sys.prefix.
    executable = Path(os.path.abspath(origin / value["python"]))
    runtime = observe_environment(executable, name)
    observed = runtime["observed"]
    require(observed["version"] == value["python_version"],
            f"{name} Python version mismatch: expected {value['python_version']}, got {observed['version']}")
    return {**value, "python": str(executable), **runtime,
            "manifest": identity(value["manifest"], origin, f"{name}.manifest")}


def source_path(path, base_roots, name):
    covered = [root for root in base_roots if inside(path, root)]
    require(covered, f"BASE {name} must be inside base_paths: {path}")
    require(any(not excluded_source_path(path, root) for root in covered),
            f"BASE {name} is inside an excluded .git subtree: {path}")


def excluded_source_path(path, root):
    current = path
    while not same_path(current, root):
        if current.name.casefold() == ".git":
            return True
        current = current.parent
    return False


def cuda_include_path(raw: Path) -> Path:
    require(raw.is_absolute() and os.pathsep not in str(raw), "CPATH must name one absolute CUDA include directory")
    path = raw.resolve()
    header = path / "cuda.h"
    require(os.pathsep not in str(path) and path.is_dir() and header.is_file() and os.access(header, os.R_OK),
            f"CUDA include directory must contain readable cuda.h: {path}")
    return path


def cuda_ptxas_path(include: Path) -> Path:
    toolkit = include.parent
    if toolkit.parent.name == "targets":
        toolkit = toolkit.parent.parent
    path = (toolkit / "bin/ptxas").resolve()
    require(inside(path, toolkit) and path.is_file() and os.access(path, os.X_OK),
            f"selected CUDA toolkit must contain executable ptxas: {path}")
    return path


def launch_paths(launch, base_roots, origin):
    result = dict(launch)
    result["env"] = dict(launch["env"])
    for key, is_directory in (("entrypoint", False), ("cwd", True)):
        path = resolve(launch[key], origin)
        source_path(path, base_roots, key)
        require(path.is_dir() if is_directory else path.is_file(), f"invalid BASE {key}: {path}")
        result[key] = str(path)
    if "PYTHONPATH" in launch["env"]:
        imports = []
        for value in launch["env"]["PYTHONPATH"].split(os.pathsep):
            require(bool(value) and Path(value).is_absolute(),
                    "PYTHONPATH entries must be absolute directories inside base_paths")
            path = resolve(value, origin)
            source_path(path, base_roots, "PYTHONPATH")
            require(path.is_dir(), f"PYTHONPATH entry must be a directory: {path}")
            imports.append(str(path))
        result["env"]["PYTHONPATH"] = os.pathsep.join(imports)
    if "CPATH" in launch["env"]:
        result["env"]["CPATH"] = str(cuda_include_path(Path(launch["env"]["CPATH"])))
    if "TRITON_PTXAS_PATH" in launch["env"]:
        require("CPATH" in result["env"], "TRITON_PTXAS_PATH requires a bound CUDA include directory")
        expected = cuda_ptxas_path(Path(result["env"]["CPATH"]))
        tool = Path(launch["env"]["TRITON_PTXAS_PATH"])
        require(tool.is_absolute() and tool.resolve() == expected,
                f"TRITON_PTXAS_PATH must point to the selected CUDA toolkit ptxas: {expected}")
        result["env"]["TRITON_PTXAS_PATH"] = str(expected)
    return result


def freeze_destination(output):
    # is_symlink uses lstat, so dangling symlinks cannot disappear through resolve.
    require(not output.is_symlink(), f"freeze destination is a symlink: {output}")
    return output.resolve()


def relative_path(value, root, name):
    raw = Path(value)
    require(not raw.is_absolute() and ".." not in raw.parts and raw.parts,
            f"path escape in {name}: {value}")
    path = resolve(value, root, exists=False)
    require(inside(path, root) and not same_path(path, root), f"path escape in {name}: {value}")
    return path


def readonly_paths(contract):
    launch_env = contract["base_launch"]["env"]
    return ([Path(item["path"]) for item in immutable_bindings(contract)] +
            [Path(contract[key]["python"]).resolve() for key in ("base_env", "target_env")] +
            [Path(launch_env[key]) for key in ("CPATH", "TRITON_PTXAS_PATH") if key in launch_env])


def check_write_boundaries(writes, readonly):
    for write in writes:
        require(not any(overlaps(write, path) for path in readonly),
                f"authorized write path overlaps immutable input: {write}")


def scope_directories(paths, transplant):
    """Pin existing directory identities, without hashing editable TARGET files."""
    result = {}
    for path in paths:
        current = path
        while True:
            if current.is_dir():
                stat = current.stat()
                result[str(current)] = {"device": stat.st_dev, "inode": stat.st_ino}
            if same_path(current, transplant):
                break
            current = current.parent
    return result


def check_write_scopes(contract):
    transplant = resolve(contract["transplant_path"], Path("/"))
    require(str(transplant) == contract["transplant_path"], "TARGET scope root path identity changed")
    scopes = []
    for name, values in (("landing_dir", [contract["landing_dir"]]), ("write_paths", contract["write_paths"])):
        for value in values:
            path = relative_path(value, transplant, f"{name} scope")
            require(path == transplant / value, f"frozen {name} scope path identity changed: {value}")
            scopes.append(path)
    for value, expected in contract["scope_directories"].items():
        path = Path(value)
        require(path.is_dir() and not path.is_symlink(), f"frozen scope directory changed: {path}")
        stat = path.stat()
        require({"device": stat.st_dev, "inode": stat.st_ino} == expected,
                f"frozen scope directory identity changed: {path}")
    landing, *writes = scopes
    require(any(inside(landing, path) for path in writes), "frozen landing scope is outside write scopes")
    check_write_boundaries(writes, readonly_paths(contract))


def preflight(task, task_path, output, *, allow_fixture=False):
    origin = task_path.resolve().parent
    require(task["evidence_kind"] != "local_fixture" or allow_fixture,
            "local_fixture is not real BASE evidence; pass --allow-fixture only for local testing")
    contract = dict(task)
    contract["base_paths"] = [identity(item, origin, "base_paths") for item in task["base_paths"]]
    base_roots = [Path(item["path"]) for item in contract["base_paths"]]
    require(all(path.is_dir() for path in base_roots), "base_paths must bind source directories")
    contract["assets"] = {key: identity(item, origin, f"assets.{key}") for key, item in task["assets"].items()}
    contract["base_env"] = environment(task["base_env"], origin, "base_env")
    contract["target_env"] = environment(task["target_env"], origin, "target_env")
    transplant = resolve(task["transplant_path"], origin)
    require(transplant.is_dir(), f"transplant_path must be a directory: {transplant}")
    contract["transplant_path"] = str(transplant)
    landing = relative_path(task["landing_dir"], transplant, "landing_dir")
    writes = [relative_path(value, transplant, "write_paths") for value in task["write_paths"]]
    require(any(inside(landing, path) for path in writes), "landing_dir is outside write_paths")
    require(len(set(writes)) == len(writes), "duplicate write_paths")
    contract["landing_dir"] = landing.relative_to(transplant).as_posix()
    contract["write_paths"] = [path.relative_to(transplant).as_posix() for path in writes]
    contract["scope_directories"] = scope_directories([landing, *writes], transplant)
    if "placement" in task:
        from task.placement import baseline
        require(contract["write_paths"] == task["write_paths"] and contract["landing_dir"] == task["landing_dir"],
                "placement must use canonical paths without aliases")
        contract["placement_baseline"] = baseline(transplant, task["placement"])
    launch = launch_paths(task["base_launch"], base_roots, origin)
    allowed = LAUNCH_PLACEHOLDERS | contract["assets"].keys()
    require(argument_fields(launch["args"]) <= allowed, "unknown/unsafe BASE argument placeholder")
    reserved = {"metrics.jsonl", "samples.json", "effective.json", "stdout.log", "stderr.log",
                "invocation.json", "gpu-guard.json"}
    artifacts = []
    for value in launch["artifacts"]:
        path = PurePosixPath(value)
        require(not path.is_absolute() and ".." not in path.parts and path.parts,
                f"path escape in base_launch.artifacts: {value}")
        artifact = path.as_posix()
        require(not PurePosixPath(artifact).parts[0].casefold() in reserved,
                f"reserved baseline artifact name (or descendant): {value}")
        artifacts.append(artifact)
    require(len({value.casefold() for value in artifacts}) == len(artifacts), "duplicate baseline artifact")
    launch["artifacts"] = artifacts
    contract["base_launch"] = launch
    readonly = readonly_paths(contract)
    check_write_boundaries(writes, readonly)
    output = freeze_destination(output)
    require(not any(overlaps(output, path) for path in readonly + [transplant, task_path.resolve()]),
            f"freeze output overlaps an input or TARGET: {output}")
    gpu_count = task["budget"]["gpus"]
    if gpu_count:
        executable = shutil.which("nvidia-smi")
        require(executable is not None, "GPU preflight blocked: nvidia-smi is unavailable")
        try:
            gpu = subprocess.run([executable, "--query-gpu=index,uuid", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            raise TaskError(f"GPU preflight blocked: {exc}") from exc
        rows = []
        for raw in gpu.stdout.splitlines():
            fields = [item.strip() for item in raw.split(",")]
            require(len(fields) == 2 and fields[0].isdigit() and fields[1],
                    "GPU preflight blocked: invalid inventory row")
            rows.append((fields[0], fields[1]))
        require(rows and len({index for index, _ in rows}) == len(rows) and
                len({uuid for _, uuid in rows}) == len(rows),
                "GPU preflight blocked: invalid or duplicate inventory identities")
        by_index = {index: uuid for index, uuid in rows}
        by_uuid = {uuid: index for index, uuid in rows}
        visible = launch["env"].get("CUDA_VISIBLE_DEVICES", "").split(",")
        require(all(visible) and len(visible) == gpu_count,
                "CUDA_VISIBLE_DEVICES must explicitly name exactly budget.gpus devices")
        selected = []
        canonical = []
        for device in visible:
            if device.isdigit():
                index = str(int(device))
                require(index in by_index, f"GPU preflight blocked: unavailable device {device}")
                canonical.append(index)
                selected.append(by_index[index])
            else:
                require(device in by_uuid, f"GPU preflight blocked: unavailable device {device}")
                canonical.append(device)
                selected.append(device)
        require(task["base_launch"].get("gpu_uuids", selected) == selected,
                "GPU preflight blocked: allocation UUIDs changed since discovery")
        require(len(set(selected)) == gpu_count, "GPU preflight blocked: duplicate physical GPU in CUDA_VISIBLE_DEVICES")
        # Keep the task owner's selectors as container-local CUDA indices.
        # NVML UUIDs are used only to prove physical uniqueness; this
        # container's CUDA runtime accepts local indices but rejects the NVML
        # UUID spelling. Canonicalize numeric spellings such as 00 to 0.
        launch["env"]["CUDA_VISIBLE_DEVICES"] = ",".join(canonical)
        contract["gpu_inventory"] = {"uuids": [uuid for _, uuid in rows],
                                      "visible_devices": canonical,
                                      "selected_uuids": selected}
    else:
        require(not launch["env"].get("CUDA_VISIBLE_DEVICES"), "zero-GPU fixture cannot expose CUDA devices")
        contract["gpu_inventory"] = {"uuids": [], "visible_devices": []}
    contract["execution_boundary"] = {
        "mode": "trusted_local_prepare", "os_sandbox": False,
        "warning": "Declared writes and before/after input digests are checked. This is not OS isolation. Run only owner-reviewed BASE code; production permissions and launcher isolation are outside this check."}
    return contract


def immutable_bindings(contract):
    result = list(contract["base_paths"]) + list(contract["assets"].values())
    result += [contract[key]["manifest"] for key in ("base_env", "target_env")]
    return result


def check_identities(contract):
    check_write_scopes(contract)
    for item in immutable_bindings(contract):
        require(fingerprint(Path(item["path"])) == item["sha256"],
                f"immutable input changed: {item['path']}")
    for name in ("base_env", "target_env"):
        env = contract[name]
        observed = observe_environment(Path(env["python"]), name)
        expected = {key: env[key] for key in observed}
        require(canonical(observed) == canonical(expected), f"immutable environment identity changed: {name}")
    launch = contract["base_launch"]
    paths = launch_paths(launch, [Path(item["path"]) for item in contract["base_paths"]], Path("/"))
    require(canonical(paths) == canonical(launch), "immutable BASE launch path identity changed")
