"""Local trusted storage and per-run Clawo IPC."""

import fcntl
import hashlib
import os
import re
import shutil
import socket
import stat
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from goal.workflow.spec import CLAWO_VERSION
from task.runner import decode_json
from task.schema import canonical


class Blocked(Exception):
    pass


class RemoteError(Blocked):
    pass


def require(condition, message):
    if not condition:
        raise Blocked(message)


def ident(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}", value),
            f"invalid identity: {value!r}")
    return value


def sha(data):
    return hashlib.sha256(data).hexdigest()


def safe(path):
    require(path.is_absolute() and path.resolve() == path, f"not a canonical protected path: {path}")
    if path.exists():
        st = path.stat()
        require(st.st_uid == os.geteuid() and not st.st_mode & 0o022, f"unprotected path: {path}")
        require(stat.S_ISDIR(st.st_mode) or (stat.S_ISREG(st.st_mode) and st.st_nlink == 1),
                f"not a private file or directory: {path}")
    return path


def read(path, *, missing=None):
    try:
        data = decode_json(safe(path).read_text())
    except FileNotFoundError:
        if missing is not None:
            return missing
        raise
    require(isinstance(data, dict), f"expected a JSON object: {path}")
    return data


def save(path, value):
    safe(path.parent)
    safe(path)
    fd, tmp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        sync_dir(path.parent)
    finally:
        Path(tmp).unlink(missing_ok=True)


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def locked(directory, name="workflow.lock"):
    with safe(directory / name).open("a") as stream:
        deadline = time.monotonic() + 4
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                require(time.monotonic() < deadline, "run is busy; retry status or resume")
                time.sleep(0.05)
        yield


# SHA-256 of the sorted "path sha256\n" manifest of dist/src/**/*.js in the
# npm archive pinned by CLAWO_INTEGRITY. Other dependencies are operator-provided.
CLAWO_JS = "71da2c6b7f1672d1fa9aa2845b7dd0283a4a70efe15b9b09c515ef4056a59bfe"
RUNNER = Path(__file__).resolve().with_name("runner.mjs")


def runner_env():
    # Never implicitly preload code into the owner or the offline reader.
    return {key: value for key, value in os.environ.items() if key not in ("NODE_OPTIONS", "NODE_PATH")}


def runner_config(config):
    require(not {"clawo_url", "token_file"}.intersection(config),
            "remove HTTP settings and configure clawo_package for a new run")
    package = config.get("clawo_package") or os.environ.get("WORKFLOW_CLAWO_PACKAGE")
    require(package and Path(package).is_absolute(), "set clawo_package or WORKFLOW_CLAWO_PACKAGE to an absolute path")
    package = Path(package).resolve(strict=True)
    metadata = decode_json((package / "package.json").read_text())
    require(metadata.get("name") == "@enderfga/claw-orchestrator" and metadata.get("version") == CLAWO_VERSION,
            f"requires Clawo {CLAWO_VERSION}")
    files = sorted((package / "dist/src").rglob("*.js"), key=str)
    manifest = "".join(f"{p.relative_to(package)} {sha(p.read_bytes())}\n" for p in files)
    require(sha(manifest.encode()) == CLAWO_JS, "Clawo runtime files differ from the pinned package")
    node = config.get("node") or shutil.which("node")
    require(node and Path(node).is_absolute(), "requires an absolute Node.js 22 executable")
    node = Path(node).resolve(strict=True)
    require(node.is_file() and os.access(node, os.X_OK), "missing Node executable")
    return {"clawo_package": str(package), "node": str(node), "node_digest": sha(node.read_bytes())}


class Clawo:
    def __init__(self, binding):
        self.binding = binding
        self.directory = Path(binding["run_dir"])
        self.run_id = binding["run_id"]

    def _exchange(self, channel, message):
        channel.settimeout(10)
        channel.sendall(canonical({"runId": self.run_id, **message}))
        channel.shutdown(socket.SHUT_WR)
        limit = 16 * 1024 * 1024
        with channel.makefile("rb") as stream:
            data = stream.read(limit + 1)
        if not data:
            raise ConnectionResetError("Clawo closed before replying")
        require(len(data) <= limit, "oversize Clawo reply")
        result = decode_json(data.decode())
        require(isinstance(result, dict) and result.get("runId") == self.run_id, "wrong Clawo run")
        if "error" in result:
            raise RemoteError(f"Clawo: {result['error']}")
        return result

    def _launch(self, message):
        runner = self.binding["runner"]
        client, child = socket.socketpair()
        with client, child:
            argv = [runner["node"], str(RUNNER), runner["clawo_package"], self.run_id, str(child.fileno())]
            with safe(self.directory / "runner.log").open("ab") as log:
                process = subprocess.Popen(argv, cwd=self.directory, stdin=subprocess.DEVNULL, stdout=log,
                                           stderr=log, env=runner_env(), pass_fds=(child.fileno(),), start_new_session=True)
            child.close()
            if message["op"] in ("start", "resume"):
                # A CLI caller exits immediately. A long-lived Python caller must
                # reap the owner later without waiting under workflow.lock.
                threading.Thread(target=process.wait, daemon=True).start()
                return self._exchange(client, message)
            try:
                reply = self._exchange(client, message)
            finally:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    raise
            require(process.returncode == 0, "Clawo reader failed")
            return reply

    def _connect(self, channel):
        path = self.directory / "runner.sock"
        if len(os.fsencode(path)) < 100:
            channel.connect(str(path))
            return
        # AF_UNIX limits the address length even when the target path is valid.
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            short = Path(tmp) / "run"
            short.symlink_to(self.directory)
            channel.connect(str(short / path.name))

    def request(self, op, *, live=False, **fields):
        message = {"op": op, **fields}
        try:
            if op == "start":
                return self._launch(message)
            with socket.socket(socket.AF_UNIX) as channel:
                channel.settimeout(4)
                try:
                    self._connect(channel)
                except (FileNotFoundError, ConnectionRefusedError):
                    if live or op == "steer":
                        raise RemoteError("live Clawo runner unavailable")
                    if op == "resume":
                        # Only after checked_state confirmed detachment under workflow.lock.
                        path = self.directory / "runner.sock"
                        if path.exists():
                            require(stat.S_ISSOCK(path.lstat().st_mode), "invalid stale Clawo socket")
                            path.unlink()
                    return self._launch(message)
                require(op != "resume", "Clawo runner is still active")
                try:
                    return self._exchange(channel, message)
                except ConnectionError:
                    # The owner can exit between connect and accept. Only reads
                    # may use the store after losing an in-flight response.
                    if live or op not in ("state", "evidence"):
                        raise
                    return self._launch(message)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise RemoteError(f"Clawo {op}: {exc}. Check {self.directory / 'runner.log'}") from exc

    def state(self, *, live=False):
        result = self.request("state", live=live)
        require(isinstance(result.get("run"), dict) and type(result.get("detached")) is bool,
                "invalid Clawo state response")
        return result["run"], result["detached"]

    def evidence(self, evidence_id):
        return self.request("evidence", evidenceId=evidence_id)["evidence"]
