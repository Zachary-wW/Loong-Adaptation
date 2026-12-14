"""Transfer only the immutable snapshot and the declared TARGET evidence.

The two endpoints run under different UIDs. No endpoint needs to traverse
the other role's private storage, and no archive paths are extracted.
"""

import os
import shutil
import stat
import tempfile
from pathlib import Path

from judge.bindings import snapshot_digest
from judge.target import CHECK_ARTIFACTS, MAX_BYTES
from task.runner import decode_json
from task.schema import canonical, require


def send_snapshot(stream, root):
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        folder = stat.S_ISDIR(info.st_mode)
        require(folder or (stat.S_ISREG(info.st_mode) and info.st_nlink == 1),
                "unsafe snapshot entry")
        stream.write(canonical([path.relative_to(root).as_posix(), stat.S_IMODE(info.st_mode),
                                None if folder else info.st_size]))
        if not folder:
            with path.open("rb") as source:
                shutil.copyfileobj(source, stream)
    stream.write(b"null\n")


def receive_snapshot(stream, root, expected):
    root.mkdir(mode=0o700)
    while True:
        entry = decode_json(stream.readline(16384))
        if entry is None:
            break
        name, mode, size = entry
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts
                and relative.parts and name == relative.as_posix(), "unsafe snapshot path")
        path = root / relative
        if size is None:
            require(mode == 0o700, "invalid snapshot directory mode")
            path.mkdir(mode=mode)
            continue
        require(type(size) is int and size >= 0 and mode in (0o400, 0o500),
                "invalid snapshot file metadata")
        with path.open("xb") as output:
            while size:
                chunk = stream.read(min(size, 1024 * 1024))
                require(chunk, "truncated snapshot")
                output.write(chunk)
                size -= len(chunk)
        path.chmod(mode)
    require(not stream.read(1) and snapshot_digest(root) == expected, "snapshot digest mismatch")


def evidence_files(request):
    yield "target-record.json"
    yield "gpu-guard.json"
    for check, names in CHECK_ARTIFACTS.items():
        for ordinal in range(1, request["repetitions"][check] + 1):
            for name in (*names, "invocation.json"):
                yield f"{check}/run-{ordinal:03d}/{name}"


def send_evidence(stream, root, request):
    stream.write(canonical(request["key"]))
    for name in evidence_files(request):
        path = root / name
        info = path.lstat()
        require(path.resolve(strict=True) == path and stat.S_ISREG(info.st_mode)
                and info.st_uid == os.geteuid() and info.st_nlink == 1
                and info.st_size <= MAX_BYTES and not info.st_mode & 0o222,
                f"unsafe TARGET transfer file: {name}")
        stream.write(canonical(info.st_size))
        stream.write(path.read_bytes())


def receive_evidence(stream, root, request, verify):
    require(decode_json(stream.readline(128)) == request["key"], "TARGET transfer key mismatch")
    stage = Path(tempfile.mkdtemp(dir=root.parent))
    try:
        for name in evidence_files(request):
            size = decode_json(stream.readline(32))
            require(type(size) is int and 0 <= size <= MAX_BYTES, "invalid TARGET transfer size")
            data = stream.read(size)
            require(len(data) == size, "truncated TARGET evidence")
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            path.chmod(0o400)
        require(not stream.read(1), "unexpected TARGET transfer data")
        verify(stage)
        for path in stage.rglob("*"):
            if path.is_dir():
                path.chmod(0o500)
        stage.chmod(0o500)
        require(not os.path.lexists(root), "TARGET evidence already exists")
        stage.rename(root)
    finally:
        if stage.exists():
            stage.chmod(0o700)
            for path in stage.rglob("*"):
                if path.is_dir():
                    path.chmod(0o700)
            shutil.rmtree(stage)
