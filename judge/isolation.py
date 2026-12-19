"""Use bubblewrap for isolated, zero-GPU local TARGET checks."""

import os
import stat
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from task import TaskError
from task.preflight import sha256_file
from task.schema import fields, require, text

from .model import sha256


class CpuSandboxUnavailable(TaskError):
    """The configured CPU isolation could not be validated or used."""


@dataclass(frozen=True)
class CpuSandbox:
    executable: Path
    digest: str

    @classmethod
    def bind(cls, value: dict) -> "CpuSandbox":
        fields(value, "CPU sandbox", ("path", "sha256"))
        executable = Path(text(value["path"], "CPU sandbox path"))
        require(executable.is_absolute() and executable.resolve(strict=True) == executable,
                "bubblewrap must be an absolute canonical path")
        return cls(executable, sha256(value["sha256"], "CPU sandbox sha256"))

    def verify(self) -> None:
        try:
            for path in self.executable.parents:
                info = path.lstat()
                require(stat.S_ISDIR(info.st_mode) and info.st_uid in (0, os.geteuid()) and not info.st_mode & 0o022,
                        f"unprotected bubblewrap path: {path}")
            info = self.executable.lstat()
            require(stat.S_ISREG(info.st_mode) and info.st_uid in (0, os.geteuid()) and info.st_nlink == 1
                    and not info.st_mode & 0o6022
                    and os.access(self.executable, os.X_OK) and sha256_file(self.executable) == self.digest,
                    "bubblewrap executable changed or is not safe to run")
        except (TaskError, OSError) as exc:
            raise CpuSandboxUnavailable(str(exc)) from exc

    def _sandbox_base_args(self) -> list[str]:
        return [str(self.executable), "--unshare-user", "--disable-userns", "--unshare-pid", "--unshare-net",
                "--unshare-ipc", "--unshare-uts", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
                "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
                "--symlink", "usr/lib64", "/lib64", "--dev", "/dev", "--tmpfs", "/tmp"]

    def _probe_namespaces(self, base_args: list[str], cwd: Path, deadline: float) -> None:
        timeout = min(deadline - time.monotonic(), 5)
        if timeout <= 0:
            raise CpuSandboxUnavailable("fixture wall-time budget exhausted before CPU sandbox preflight")
        argv = [*base_args, "--chdir", "/", "--clearenv", "--", "/usr/bin/true"]
        try:
            probe = subprocess.run(argv, cwd=cwd, env={}, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   timeout=timeout, start_new_session=True)
        except subprocess.TimeoutExpired:
            raise CpuSandboxUnavailable("CPU sandbox unavailable: namespace preflight timed out") from None
        except OSError:
            raise CpuSandboxUnavailable("CPU sandbox unavailable: namespace preflight could not start") from None
        if probe.returncode:
            raise CpuSandboxUnavailable(f"CPU sandbox unavailable: namespace preflight exited {probe.returncode}")

    def command(self, python: str, collector: Path, snapshot: Path, contract: Path, output: Path,
                assets: list[Path], check_args: list[str], *,
                probe_deadline: float | None = None) -> list[str]:
        try:
            self.verify()
            # This layout deliberately admits only system Python, no host venv or devices.
            require(Path(python).is_relative_to("/usr/bin") and Path(python).resolve().is_relative_to("/usr/bin"),
                    "isolated CPU TARGET requires system Python under /usr/bin")
            base_args = self._sandbox_base_args()
            argv = [*base_args,
                    "--ro-bind", str(snapshot), "/inputs/snapshot", "--ro-bind", str(collector), "/inputs/collector.py",
                    "--ro-bind", str(contract), "/inputs/task.yaml", "--bind", str(output), "/output", "--chdir", "/output",
                    "--clearenv", "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "LANG", "C.UTF-8",
                    "--setenv", "HOME", "/output/runtime", "--setenv", "TMPDIR", "/tmp",
                    "--setenv", "XDG_CACHE_HOME", "/output/runtime", "--setenv", "CUDA_VISIBLE_DEVICES", ""]
            reserved = tuple(Path(path) for path in ("/usr", "/bin", "/lib", "/lib64", "/proc", "/dev", "/inputs", "/output"))
            for asset in sorted(set(assets)):
                require(not any(asset.is_relative_to(path) or path.is_relative_to(asset) for path in reserved),
                        f"asset overlaps an isolated TARGET mount: {asset}")
                argv.extend(["--ro-bind", str(asset), str(asset)])
        except CpuSandboxUnavailable:
            raise
        except (TaskError, OSError) as exc:
            raise CpuSandboxUnavailable(str(exc)) from exc
        if probe_deadline is not None:
            self._probe_namespaces(base_args, output, probe_deadline)
        return [*argv, "--", python, "-I", "-B", "/inputs/collector.py", "--snapshot", "/inputs/snapshot",
                "--output-dir", "/output", "--contract", "/inputs/task.yaml", *check_args]
