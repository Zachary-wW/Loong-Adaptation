"""Local trusted storage and the pinned Clawo HTTP interface."""

import fcntl
import hashlib
import http.client
import os
import re
import stat
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlencode, urlsplit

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


def endpoint(url):
    parts = urlsplit(url)
    require(parts.scheme == "http" and parts.hostname in ("127.0.0.1", "::1") and parts.port
            and not (parts.path or parts.query or parts.fragment or parts.username or parts.password),
            "Clawo URL must be an explicit loopback HTTP origin")
    return parts.hostname, parts.port


class Clawo:
    def __init__(self, binding):
        self.host, self.port = endpoint(binding["clawo_url"])
        self.token_file = binding["token_file"]
        self.run_id = binding["run_id"]

    def request(self, path, body=None):
        connection = http.client.HTTPConnection(self.host, self.port, timeout=4)
        headers = {"Content-Type": "application/json", "Connection": "close"}
        if self.token_file:
            token_file = safe(Path(self.token_file))
            require(token_file.is_file() and not token_file.stat().st_mode & 0o077, "Clawo token file must be private")
            token = token_file.read_text().strip()
            require(bool(token), "empty Clawo token")
            headers["Authorization"] = "Bearer " + token
        try:
            connection.request("GET" if body is None else "POST", path,
                               None if body is None else canonical(body), headers)
            response = connection.getresponse()
            result = decode_json(response.read(16 * 1024 * 1024 + 1).decode())
        except (OSError, ValueError, http.client.HTTPException) as exc:
            raise RemoteError(f"Clawo {path}: {exc}") from exc
        finally:
            connection.close()
        if response.status != 200 or not isinstance(result, dict) or result.get("ok") is not True:
            raise RemoteError(f"Clawo {path}: HTTP {response.status}: {result}")
        return result

    def state(self):
        result = self.request(f"/workflow/{self.run_id}/state")
        require(isinstance(result.get("run"), dict) and type(result.get("detached")) is bool,
                "invalid Clawo state response")
        return result["run"], result["detached"]

    def evidence(self, evidence_id):
        return self.request(f"/workflow/{self.run_id}/evidence?" + urlencode({"evidenceId": evidence_id}))["evidence"]
