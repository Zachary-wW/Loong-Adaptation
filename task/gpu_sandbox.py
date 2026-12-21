"""Bind the operator's GPU isolation executable and build its collector command."""

import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

from task import TaskError
from task.launcher import LAUNCHER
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


def sandbox_protocol(value: dict) -> str | None:
    fields(value, "GPU sandbox", ("path", "sha256"), ("protocol",))
    if "protocol" in value:
        require(value["protocol"] == LAUNCHER, "unsupported GPU sandbox protocol")
    return value.get("protocol")


@dataclass(frozen=True)
class GpuSandbox:
    """An omitted protocol preserves the original Bubblewrap binding."""

    executable: Path
    digest: str
    protocol: str | None = None

    @classmethod
    def bind(cls, value: dict) -> "GpuSandbox":
        protocol = sandbox_protocol(value)
        path = _canonical_file(Path(text(value["path"], "GPU sandbox path")), "GPU sandbox")
        return cls(path, _digest(value["sha256"], "GPU sandbox sha256"), protocol)

    def record(self) -> dict:
        result = {"path": str(self.executable), "sha256": self.digest}
        if self.protocol is not None:
            result["protocol"] = self.protocol
        return result

    def verify(self) -> None:
        for path in self.executable.parents:
            info = path.lstat()
            # A sticky temporary root can contain the operator's private directory.
            writable = info.st_mode & 0o022
            require(stat.S_ISDIR(info.st_mode) and info.st_uid in (0, os.geteuid())
                    and (not writable or info.st_mode & stat.S_ISVTX),
                    f"unprotected GPU sandbox path: {path}")
        info = self.executable.lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_uid in (0, os.geteuid())
                and info.st_nlink == 1 and not info.st_mode & 0o6022
                and os.access(self.executable, os.X_OK)
                and sha256_file(self.executable) == self.digest,
                "GPU sandbox executable changed or is not safe to run")

    @staticmethod
    def _selectors(gpu_devices: list[str] | tuple[str, ...]) -> list[str]:
        require(isinstance(gpu_devices, (list, tuple)) and gpu_devices,
                "GPU allocation must contain at least one device")
        canonical: list[str] = []
        for value in gpu_devices:
            require(isinstance(value, str) and value.isdigit(),
                    "GPU device must be a nonnegative integer selector")
            canonical.append(str(int(value)))
        require(len(canonical) == len(set(canonical)),
                "GPU allocation contains duplicate devices")
        return canonical

    @staticmethod
    def device_paths(gpu_devices: list[str] | tuple[str, ...]) -> list[Path]:
        paths = []
        for index in GpuSandbox._selectors(gpu_devices):
            path = DEVICE_ROOT / f"nvidia{index}"
            require(path.exists() and not path.is_symlink() and not path.is_dir(),
                    f"selected GPU device does not exist: {path}")
            paths.append(path)
        return paths

    def launch_environment(self, gpu_devices: list[str] | tuple[str, ...]) -> dict[str, str]:
        env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}
        if self.protocol == LAUNCHER:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(self._selectors(gpu_devices))
        return env

    def environment(self, gpu_devices: list[str] | tuple[str, ...]) -> dict[str, str]:
        if self.protocol == LAUNCHER:
            return self.launch_environment(gpu_devices)
        canonical = self._selectors(gpu_devices)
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
                gpu_devices: list[str] | tuple[str, ...], *, gpu_uuids: tuple[str, ...] = ()) -> list[str]:
        self.verify()
        require(Path(python).is_absolute() and Path(python).is_file(),
                "TARGET Python executable must be an absolute file")
        require(output.is_dir(), f"TARGET output directory does not exist: {output}")
        require(collector.is_file() and snapshot.is_dir() and contract.is_file(),
                "TARGET collector, snapshot or contract is missing")
        if self.protocol == LAUNCHER:
            selected_values = self._selectors(gpu_devices)
            require(len(gpu_uuids) == len(selected_values) == len(set(gpu_uuids))
                    and all(isinstance(uid, str) and uid.startswith("GPU-") for uid in gpu_uuids),
                    "GPU sandbox requires one UUID per selector")
            argv = [str(self.executable), "--protocol", LAUNCHER,
                    "--python", python, "--collector", str(collector), "--snapshot", str(snapshot),
                    "--contract", str(contract), "--output-dir", str(output)]
            for index, uid in zip(selected_values, gpu_uuids, strict=True):
                argv.extend(["--gpu", index, uid])
            for asset in sorted(set(assets)):
                require(asset.is_absolute(), f"TARGET asset path is not absolute: {asset}")
                argv.extend(["--asset", str(asset)])
            return [*argv, *check_args]

        selected_paths = self.device_paths(gpu_devices)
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
        for selected, value in zip(selected_paths, gpu_devices, strict=True):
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
        for key, value in self.environment(gpu_devices).items():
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
