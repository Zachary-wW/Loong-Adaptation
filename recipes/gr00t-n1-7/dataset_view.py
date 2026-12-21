"""Stage writable LeRobot metadata for the native GR00T dataset factory."""

import os
import shutil
import stat
import tempfile
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path

from preflight import FINGERPRINT_ERROR, FINGERPRINTS, inspect_inputs, read_json, require_object


def require_type(path, predicate, label):
    try:
        info = path.lstat()
    except OSError as error:
        raise ValueError(f"{path}: expected {label}") from error
    if not predicate(info.st_mode):
        raise ValueError(f"{path}: expected {label}, without a symlink")


def directory(path):
    path = Path(path)
    require_type(path, stat.S_ISDIR, "a directory")
    return path.resolve(strict=True)


def check_runtime(runtime, *input_dirs):
    info = runtime.stat()
    if info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError(f"{runtime}: runtime directory must be private and owned by the caller")
    if any(ancestor.samefile(source)
           for ancestor in (runtime, *runtime.parents) for source in input_dirs):
        raise ValueError(f"{runtime}: runtime directory must be outside the input directories")


def copy_file(source, destination):
    shutil.copyfile(source, destination)
    destination.chmod(0o600)


def copy_meta(source, destination):
    destination.mkdir(mode=0o700)
    for entry in source.iterdir():
        target = destination / entry.name
        mode = entry.lstat().st_mode
        if stat.S_ISDIR(mode):
            copy_meta(entry, target)
        elif stat.S_ISREG(mode):
            copy_file(entry, target)
        else:
            raise ValueError(f"{entry}: metadata must be a regular file or directory")


def same_json(left, right):
    if type(left) in (int, Decimal):
        return type(right) in (int, Decimal) and left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            same_json(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(same_json(a, b) for a, b in zip(left, right))
    return left == right


def install_derived(derived, destination, original, sources):
    if FINGERPRINTS not in original:
        raise ValueError(f"relative_stats.json: no {FINGERPRINTS} metadata to replace")

    receipt = derived / "provenance.json"
    require_type(receipt, stat.S_ISREG, "a regular provenance file")
    provenance = read_json(receipt, {}, dataset=derived)
    recorded = require_object(provenance.get("sources"), "provenance.json.sources")
    if recorded.keys() != sources.keys():
        raise ValueError("provenance.json: source digest entries do not match preflight inputs")
    for name, current in sources.items():
        entry = require_object(recorded[name], f"provenance.json.sources.{name}")
        if not isinstance(entry.get("path"), str) or not entry["path"]:
            raise ValueError(f"provenance.json: missing source path for {name}")
        if entry.get("sha256") != current["sha256"]:
            raise ValueError(f"provenance.json: source digest mismatch for {name}")

    removed = {FINGERPRINTS: original[FINGERPRINTS]}
    if not same_json(provenance.get("removed_metadata"), removed):
        raise ValueError(f"provenance.json: {FINGERPRINTS} mismatch")

    candidate = derived / "relative_stats.json"
    require_type(candidate, stat.S_ISREG, "a regular derived statistics file")
    copy_file(candidate, destination)
    installed = {}
    relative = read_json(destination, installed)
    if installed[destination.name]["sha256"] != provenance.get("derived_relative_stats_sha256"):
        raise ValueError("relative_stats.json: derived file digest mismatch")
    expected = {key: value for key, value in original.items() if key != FINGERPRINTS}
    if not same_json(relative, expected):
        raise ValueError("relative_stats.json: derived statistical values differ from the source")


def snapshot_stats(view):
    meta = view / "meta"
    require_type(meta, stat.S_ISDIR, "a metadata directory")
    snapshot = {}
    for name in ("stats.json", "relative_stats.json"):
        file = meta / name
        if name == "relative_stats.json" and not (file.exists() or file.is_symlink()):
            continue
        require_type(file, stat.S_ISREG, "a regular statistics file")
        snapshot[name] = read_json(file, {}, dataset=view)
    return snapshot


@contextmanager
def dataset_view(dataset, *, modality_config, runtime_dir, derived_stats=None):
    """Yield a temporary dataset with private metadata and linked payloads."""
    dataset = directory(dataset)
    runtime = directory(runtime_dir)
    inputs = [dataset]
    if derived_stats is not None:
        derived_stats = directory(derived_stats)
        inputs.append(derived_stats)
    check_runtime(runtime, *inputs)
    config = Path(modality_config)
    require_type(config, stat.S_ISREG, "a regular modality config file")
    metadata = directory(dataset / "meta")
    payloads = {"data": directory(dataset / "data")}
    videos = dataset / "videos"
    if videos.exists() or videos.is_symlink():
        payloads["videos"] = directory(videos)

    with tempfile.TemporaryDirectory(prefix="gr00t-dataset-", dir=runtime) as temporary:
        view = Path(temporary)
        copy_meta(metadata, view / "meta")
        sources = {}
        _, relative = inspect_inputs(view, config, sources)
        if derived_stats is not None:
            install_derived(derived_stats, view / "meta" / "relative_stats.json", relative, sources)
        elif FINGERPRINTS in relative:
            raise ValueError(f"{FINGERPRINT_ERROR}. Bind an explicit derived_stats directory")
        for name, payload in payloads.items():
            (view / name).symlink_to(payload, target_is_directory=True)
        before = snapshot_stats(view)
        yield view
        after = snapshot_stats(view)
        for name in before.keys() | after.keys():
            previous, current = before.get(name), after.get(name)
            if previous is None and current == {}:
                continue  # The native factory can create an empty relative cache.
            if not same_json(previous, current):
                raise ValueError(f"{name}: statistical values changed in the dataset view")
