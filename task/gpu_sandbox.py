"""Run one owner-reviewed TARGET collector with an explicit GPU allocation.

The sandbox is intentionally a launcher, not an attestation.  The Task layer
still owns the frozen inputs, the GPU guard and the published evidence; this
module only turns those bindings into a bubblewrap command whose mount and
device set is small enough to audit.
"""

import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

from task import TaskError
from task.preflight import sha256_file
from task.schema import fields, require, text


# The runtime may be a container-local CUDA index.  Tests replace this root
# with a temporary directory so the command can be inspected without a GPU.
DEVICE_ROOT = Path("/dev")

AUXILIARY_DEVICES = (
    "nvidiactl",
    "nvidia-uvm",
    "nvidia-uvm-tools",
    "nvidia-modeset",
    "nvidia-caps",
)

# Appended after the caller's entries so the verified CUDA/torch/UCC/UCX/OpenMPI
# locations are available even when the host exports an incomplete path list.
DEFAULT_LD_LIBRARY_PATH = (
    "/usr/local/nvshmem/lib",
    "/usr/local/cuda/lib64",
    "/usr/local/lib/python3.12/dist-packages/torch/lib",
    "/usr/local/lib/python3.12/dist-packages/torch_tensorrt/lib",
    "/usr/local/cuda/compat/lib",
    "/usr/local/nvidia/lib",
    "/usr/local/nvidia/lib64",
    "/opt/hpcx/ucc/lib",
    "/opt/hpcx/ucx/lib",
    "/opt/hpcx/ompi/lib",
)


def _digest(value: object, name: str) -> str:
    require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value),
            f"invalid {name}")
    return value


def _canonical_file(path: Path, name: str) -> Path:
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise TaskError(f"missing {name}: {path}") from exc
    require(path.is_absolute() and resolved == path, f"{name} must be an absolute canonical path")
    require(resolved.is_file(), f"{name} must be a regular file: {path}")
    return resolved


def _python_bindings(python: Path) -> list[Path]:
    """Return read-only roots needed for an interpreter outside /usr."""
    # Keep the lexical executable path: a virtualenv's ``bin/python`` is often
    # a symlink to /usr/bin/python, so resolving it first loses the venv root.
    lexical = Path(os.path.abspath(python))
    for parent in (lexical.parent, *lexical.parents):
        if (parent / "pyvenv.cfg").is_file():
            return [parent]
    resolved = python.resolve(strict=True)
    if resolved.is_relative_to("/usr"):
        return []
    for parent in (resolved.parent, *resolved.parents):
        if (parent / "pyvenv.cfg").is_file():
            return [parent]
    prefix = resolved.parent.parent
    if (prefix / "lib").is_dir():
        return [prefix]
    return [resolved]


@dataclass(frozen=True)
class GpuSandbox:
    """A pinned bubblewrap binary and the one-GPU command it builds."""

    executable: Path
    digest: str

    @classmethod
    def bind(cls, value: dict) -> "GpuSandbox":
        fields(value, "GPU sandbox", ("path", "sha256"))
        path = Path(text(value["path"], "GPU sandbox path"))
        digest = _digest(value["sha256"], "GPU sandbox sha256")
        # The same test escape hatch used by the CPU isolation tests.  A
        # production binding always comes from the protected target JSON.
        override = os.environ.get("MODELADAPTER_TEST_BWRAP")
        if override:
            path = Path(override)
            require(path.is_absolute(), "MODELADAPTER_TEST_BWRAP must be an absolute path")
            digest = sha256_file(path)
        else:
            path = _canonical_file(path, "GPU sandbox")
        return cls(path, digest)

    def verify(self) -> None:
        override = os.environ.get("MODELADAPTER_TEST_BWRAP")
        testing = False
        if override:
            try:
                testing = Path(override).resolve(strict=True) == self.executable.resolve(strict=True)
            except OSError:
                testing = False
        if not testing:
            for path in self.executable.parents:
                info = path.lstat()
                # A world-writable sticky directory such as /tmp prevents other
                # users from replacing the private owner-only directory beneath it.
                # Every other ancestor must be owner-rooted and non-writable.
                writable = info.st_mode & 0o022
                require(stat.S_ISDIR(info.st_mode) and info.st_uid in (0, os.geteuid())
                        and (not writable or info.st_mode & stat.S_ISVTX),
                        f"unprotected bubblewrap path: {path}")
        info = self.executable.lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_uid in (0, os.geteuid())
                and info.st_nlink == 1 and not info.st_mode & 0o6022
                and os.access(self.executable, os.X_OK)
                and sha256_file(self.executable) == self.digest,
                "bubblewrap executable changed or is not safe to run")

    @staticmethod
    def device_paths(gpu_devices: list[str] | tuple[str, ...]) -> list[Path]:
        require(isinstance(gpu_devices, (list, tuple)) and gpu_devices,
                "GPU allocation must contain at least one device")
        canonical: list[str] = []
        for value in gpu_devices:
            require(isinstance(value, str) and value.isdigit(),
                    "GPU device must be a nonnegative integer selector")
            canonical.append(str(int(value)))
        require(len(canonical) == len(set(canonical)),
                "GPU allocation contains duplicate devices")
        paths = []
        for index in canonical:
            path = DEVICE_ROOT / f"nvidia{index}"
            require(path.exists() and not path.is_symlink() and not path.is_dir(),
                    f"selected GPU device does not exist: {path}")
            paths.append(path)
        return paths

    @staticmethod
    def environment(gpu_devices: list[str] | tuple[str, ...]) -> dict[str, str]:
        _ = GpuSandbox.device_paths(gpu_devices)
        canonical = [str(int(value)) for value in gpu_devices]
        host_library_path = [
            entry for entry in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if entry
        ]
        library_path = os.pathsep.join(dict.fromkeys([*host_library_path, *DEFAULT_LD_LIBRARY_PATH]))
        return {
            "PATH": "/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "LANG": "C.UTF-8",
            "USER": "root",
            "LOGNAME": "root",
            "CUDA_HOME": "/usr/local/cuda",
            "CUDA_PATH": "/usr/local/cuda",
            "CPATH": "/usr/local/cuda/include",
            "LIBRARY_PATH": "/usr/local/cuda/lib64",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HOME": "/output/runtime",
            "TMPDIR": "/tmp",
            "XDG_CACHE_HOME": "/output/runtime",
            "LD_LIBRARY_PATH": library_path,
            "CUDA_VISIBLE_DEVICES": ",".join(canonical),
        }

    def command(self, python: str, collector: Path, snapshot: Path, contract: Path,
                output: Path, assets: list[Path], check_args: list[str],
                gpu_devices: list[str] | tuple[str, ...]) -> list[str]:
        self.verify()
        require(Path(python).is_absolute() and Path(python).is_file(),
                "TARGET Python executable must be an absolute file")
        require(output.is_dir(), f"TARGET output directory does not exist: {output}")
        require(collector.is_file() and snapshot.is_dir() and contract.is_file(),
                "TARGET collector, snapshot or contract is missing")
        selected_paths = self.device_paths(gpu_devices)
        selected_values = [str(int(value)) for value in gpu_devices]
        for path in ("/usr", "/usr/local", "/opt", "/etc/alternatives", "/sys"):
            require(Path(path).exists(), f"required GPU sandbox mount is missing: {path}")

        argv = [
            str(self.executable),
            "--unshare-user", "--disable-userns", "--unshare-pid", "--unshare-net",
            "--unshare-ipc", "--unshare-uts", "--die-with-parent", "--new-session",
            "--cap-drop", "ALL",
            "--dev", "/dev",
            "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/sbin", "/sbin",
            "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64",
            "--ro-bind", "/usr/local", "/usr/local",
            "--ro-bind", "/opt", "/opt",
            "--ro-bind", "/etc/alternatives", "/etc/alternatives",
            "--ro-bind", "/etc/passwd", "/etc/passwd",
            "--ro-bind", "/etc/group", "/etc/group",
            "--ro-bind", "/etc/nsswitch.conf", "/etc/nsswitch.conf",
            "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
            "--ro-bind", "/etc/ld.so.conf", "/etc/ld.so.conf",
            "--ro-bind", "/etc/ld.so.conf.d", "/etc/ld.so.conf.d",
            "--ro-bind", "/sys", "/sys",
            "--proc", "/proc",
            "--tmpfs", "/tmp",
        ]
        # NCCL and multiprocess collectives need a writable shared-memory
        # directory.  ``--dev /dev`` alone does not guarantee one.
        argv.extend(["--tmpfs", "/dev/shm"])
        for name in AUXILIARY_DEVICES:
            argv.extend(["--dev-bind-try", str(DEVICE_ROOT / name), f"/dev/{name}"])
        for selected, value in zip(selected_paths, selected_values, strict=True):
            argv.extend(["--dev-bind", str(selected), f"/dev/nvidia{int(value)}"])
        for root in _python_bindings(Path(python)):
            argv.extend(["--ro-bind", str(root), str(root)])
        argv.extend([
            "--ro-bind", str(snapshot), "/inputs/snapshot",
            "--ro-bind", str(collector), "/inputs/collector.py",
            "--ro-bind", str(contract), "/inputs/task.yaml",
            "--bind", str(output), "/output",
            "--chdir", "/output",
            "--clearenv",
        ])
        gpu_allocation = [str(int(value)) for value in gpu_devices]
        for key, value in self.environment(gpu_allocation).items():
            argv.extend(["--setenv", key, value])

        reserved = tuple(Path(path) for path in
                         ("/usr", "/bin", "/lib", "/lib64", "/proc", "/dev", "/inputs", "/output"))
        for asset in sorted(set(assets)):
            require(asset.is_absolute(), f"TARGET asset path is not absolute: {asset}")
            require(not any(asset.is_relative_to(path) or path.is_relative_to(asset)
                            for path in reserved),
                    f"asset overlaps an isolated TARGET mount: {asset}")
            argv.extend(["--ro-bind", str(asset), str(asset)])
        argv.extend(["--", python, "-I", "-B", "/inputs/collector.py",
                     "--snapshot", "/inputs/snapshot", "--output-dir", "/output",
                     "--contract", "/inputs/task.yaml", *check_args])
        return argv
