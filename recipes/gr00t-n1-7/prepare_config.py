"""Export the validated pre-run configuration of the GR00T N1.7 single-GPU launcher."""

import argparse
from dataclasses import MISSING, asdict, fields
from enum import Enum
import errno
import hashlib
import importlib.metadata
from importlib.machinery import PathFinder
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from types import ModuleType


SHELL = "examples/finetune.sh"
ENTRY = "gr00t/experiment/launch_finetune.py"
# Reviewed entrypoints from Isaac-GR00T 23ace64f17aa5015259b8609d371eb61a357c776.
SHELL_SHA256 = "39dd8ae4deae78a65cfdfa45226c47c57257e66fb2a4d3dc3f7c5348687dd587"
ENTRY_SHA256 = "053348390bec9f25f682fec95ffda7015d278cd3924c0a3b696f1a0ac2739145"
RUN_MODULE = "gr00t.experiment.experiment"
LAUNCH_ENV = {
    "SAVE_STEPS", "MAX_STEPS", "DATALOADER_NUM_WORKERS", "GLOBAL_BATCH_SIZE",
    "SHARD_SIZE", "NUM_SHARDS_PER_EPOCH", "EPISODE_SAMPLING_RATE",
}
INPUT_FLAGS = {
    "base_model_path": "base_model_path",
    "dataset_path": "dataset_path",
    "embodiment_tag": "embodiment_tag",
    "output_dir": "training_output_dir",
    "modality_config_path": "modality_config",
}
OPTIONAL_FLAGS = ("experiment_name", "wandb_project", "state_dropout_prob", "save_only_model")
CAPTURE_EXEC = b"""
exec() {
    printf '%s\\0' "$@"
    exit 0
}
"""


class CapturedRun(BaseException):
    pass


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def reviewed_bytes(root, relative, expected):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"upstream entrypoint resolves outside the supplied root: {relative}")
    content = path.read_bytes()
    if sha256(content) != expected:
        raise ValueError(f"unsupported upstream entrypoint: {relative}")
    return content


def capture_argv(script, root, flags, overrides):
    result = subprocess.run(
        ["/bin/bash", "--noprofile", "--norc", "-s", "--", *flags],
        cwd=root, input=CAPTURE_EXEC + script,
        env={
            "PATH": os.devnull, "CUDA_VISIBLE_DEVICES": "-1",
            "USE_WANDB": "0", "NUM_GPUS": "1", **overrides,
        },
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10, check=False,
    )
    if result.returncode:
        diagnostic = result.stderr.decode(errors="replace").splitlines()
        reason = diagnostic[-1] if diagnostic else "no diagnostic"
        raise ValueError(f"upstream Bash capture exited {result.returncode}: {reason}")
    command = result.stdout.split(b"\0")
    if command[:2] != [b"python", ENTRY.encode()] or command[-1] != b"":
        raise ValueError("could not capture the supported single-GPU Python command")
    return [os.fsdecode(value) for value in command[1:-1]]


def option_names(argv):
    return {
        arg[2:].partition("=")[0].replace("-", "_").removeprefix("no_")
        for arg in argv if arg.startswith("--")
    }


def declared_defaults(obj, skip=()):
    return {
        field.name: field.default if field.default is not MISSING else field.default_factory()
        for field in fields(obj)
        if field.name not in skip
        and (field.default is not MISSING or field.default_factory is not MISSING)
    }


def offline_audit(attempts):
    def audit(event, args):
        if event == "socket.__new__" and args[1:] == (socket.AF_INET6, socket.SOCK_STREAM, 0):
            return
        if event == "socket.bind":
            sock, address = args
            if (address[:2] == ("::1", 0)
                    and sock.family == socket.AF_INET6 and sock.type == socket.SOCK_STREAM):
                # urllib3 treats EAFNOSUPPORT as IPv6 unavailable. The bind never runs.
                raise OSError(errno.EAFNOSUPPORT, "IPv6 loopback probe disabled for preparation")
        if event.startswith("socket.") or event in {
            "os.exec", "os.fork", "os.forkpty", "os.posix_spawn", "os.system",
            "pty.spawn", "subprocess.Popen", "urllib.Request",
        }:
            attempts.append(event)
            raise RuntimeError(f"offline preparation blocked {event}")

    sys.addaudithook(audit)


def module_source(name, module):
    filename = vars(module).get("__file__") if type(module) is ModuleType else None
    if not isinstance(filename, str) or not Path(filename).is_absolute():
        raise ValueError(f"configuration module has no absolute source file: {name}")
    return Path(filename).resolve()


def native_config(root, entry, argv, inputs, home):
    modality = Path(inputs["modality_config_path"])
    os.environ.clear()
    os.environ.update(
        HOME=home, XDG_CACHE_HOME=home, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="",
        NVIDIA_VISIBLE_DEVICES="void", WANDB_MODE="disabled",
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
        NO_ALBUMENTATIONS_UPDATE="1",
    )
    os.chdir(root)
    sys.dont_write_bytecode = True
    sys.pycache_prefix = home
    sys.path.insert(0, str(root))
    sys.argv = argv
    attempts = []
    offline_audit(attempts)

    result = {}
    parsed = {}
    registered_before = set()

    def capture(config):
        tag, = (dataset.embodiment_tag for dataset in config.data.datasets)
        if tag in registered_before:
            raise ValueError(f"embodiment {tag!r} was already registered before loading the modality file")
        if module_source(modality.stem, sys.modules.get(modality.stem)) != modality:
            raise ValueError("the requested modality module was not loaded")
        if config.training.num_gpus != 1 or config.training.use_wandb:
            raise ValueError("native configuration must use one logical GPU with W&B disabled")
        config.validate()
        training = asdict(config.training)
        per_device = training["batch_size"]
        if per_device is None:
            per_device = training["global_batch_size"] // training["num_gpus"]
        data = asdict(config.data)
        modalities = data.pop("modality_configs")
        result.update(
            modalities=modalities[tag],
            config={
                "embodiment_tag": tag, "training": training, "data": data,
                "model": asdict(config.model),
                "summary": {
                    "per_device_train_batch_size": per_device,
                    "effective_batch_size": (
                        per_device * training["num_gpus"] * training["gradient_accumulation_steps"]
                    ),
                },
            },
            config_dataclass_defaults={
                "training": declared_defaults(config.training),
                "data": declared_defaults(config.data, skip=("modality_configs",)),
                "model": declared_defaults(config.model),
            },
        )
        raise CapturedRun

    stub = ModuleType(RUN_MODULE)
    stub.run = capture
    sys.modules[RUN_MODULE] = stub

    import tyro

    native_cli = tyro.cli

    def parse(cls, **kwargs):
        ft = native_cli(cls, **kwargs)
        if any(getattr(ft, name) != value for name, value in inputs.items()):
            raise ValueError("native parser changed a required launch input")
        if ft.num_gpus != 1 or ft.use_wandb:
            raise ValueError("native arguments must use one logical GPU with W&B disabled")
        spec = PathFinder.find_spec(modality.stem, [*sys.path, str(modality.parent)])
        if (modality.stem in sys.modules or spec is None or not spec.origin
                or Path(spec.origin).resolve() != modality):
            raise ValueError("modality import does not resolve to the supplied file")
        from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

        registered_before.update(MODALITY_CONFIGS)
        parsed.update(values=asdict(ft), defaults=declared_defaults(ft))
        return ft

    tyro.cli = parse
    try:
        exec(compile(entry, str(root / ENTRY), "exec"),
             {"__name__": "__main__", "__file__": str(root / ENTRY)})
    except CapturedRun:
        pass
    if attempts:
        raise ValueError(f"offline preparation blocked {attempts[0]}")
    if not result or not parsed or sys.modules.get(RUN_MODULE) is not stub:
        raise ValueError("native entry did not reach the validated run boundary")
    return result, parsed


def sources(root, initial):
    if any(sha256(path.read_bytes()) != digest for path, digest in initial.items()):
        raise ValueError("a configuration source changed during capture")
    checked = dict(initial)
    for name, module in tuple(sys.modules.items()):
        if name == RUN_MODULE or not (name == "gr00t" or name.startswith("gr00t.")):
            continue
        path = module_source(name, module)
        if not path.is_relative_to(root):
            raise ValueError(f"upstream module loaded outside the supplied root: {name}")
        if path not in checked:
            checked[path] = sha256(path.read_bytes())
    return {str(path): digest for path, digest in checked.items()}


def serialize(value):
    if isinstance(value, Enum):
        return value.name
    raise TypeError(f"unsupported native configuration type: {type(value).__name__}")


def package_versions():
    versions = {}
    for package in ("tyro", "transformers", "accelerate", "torch"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def export_path(path, input_dirs):
    parent = path.parent.resolve(strict=True)
    output = parent / path.name
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    for directory in input_dirs:
        if directory.is_dir() and any(
            ancestor.samefile(directory) for ancestor in (parent, *parent.parents)
        ):
            raise ValueError(f"output is inside an input directory: {directory}")
    return output


def prepare(args):
    root = args.upstream_root.resolve(strict=True)
    output = export_path(args.output, (root, root / args.dataset_path, root / args.base_model_path))
    script = reviewed_bytes(root, SHELL, SHELL_SHA256)
    entry = reviewed_bytes(root, ENTRY, ENTRY_SHA256)
    args.modality_config = str((root / args.modality_config).resolve(strict=True))
    modality = Path(args.modality_config)
    if not modality.is_file() or modality.suffix != ".py" or not modality.stem.isidentifier():
        raise ValueError("modality config must be a Python file with an importable module name")
    initial = {
        root / SHELL: sha256(script), root / ENTRY: sha256(entry),
        modality: sha256(modality.read_bytes()),
    }
    inputs = {name: getattr(args, option) for name, option in INPUT_FLAGS.items()}
    flags = [token for name, value in inputs.items()
             for token in ("--" + name.replace("_", "-"), value)]
    optional = {name: getattr(args, name) for name in OPTIONAL_FLAGS if getattr(args, name)}
    overrides = {}
    for setting in args.set:
        name, _, value = setting.partition("=")
        if name not in LAUNCH_ENV or not value or name in overrides:
            raise ValueError(f"invalid or duplicate launcher environment setting: {name}")
        overrides[name] = value
    if args.extra and args.extra[0] != "--":
        raise ValueError("native arguments must follow --")
    extra = args.extra[1:]
    extra_names = option_names(extra)
    protected = {*INPUT_FLAGS, "use_wandb", "num_gpus", "help"}
    if protected & extra_names or "-h" in extra:
        raise ValueError("extra arguments may not replace launch inputs, GPU count or W&B settings")
    default_argv = capture_argv(script, root, flags, {})
    for name, value in optional.items():
        flags.append("--" + name.replace("_", "-"))
        if value is not True:
            flags.append(value)
    argv = capture_argv(script, root, [*flags, "--", *extra], overrides)

    with tempfile.TemporaryDirectory(prefix="gr00t-config-") as home:
        result, parsed = native_config(root, entry, argv, inputs, home)
        cli_sources = dict.fromkeys(parsed["values"], "native_cli_default")
        cli_sources.update(dict.fromkeys(option_names(default_argv), "launcher_default"))
        cli_sources.update({name.lower(): f"launcher_env:{name}" for name in overrides})
        cli_sources.update(dict.fromkeys([*inputs, *optional], "explicit_launcher_input"))
        cli_sources.update(dict.fromkeys(extra_names, "extra_argv"))
        cli_sources.update(num_gpus="capture_single_gpu", use_wandb="capture_disabled")
        provenance = {
            "scope": "validated before experiment.run; no training or checkpoint loading",
            "upstream_root": str(root),
            "argv": argv,
            "launcher_default_argv": default_argv,
            "launcher_env_overrides": overrides,
            "native_cli_values": parsed["values"],
            "native_cli_defaults": parsed["defaults"],
            "cli_sources": cli_sources,
            "config_dataclass_defaults": result["config_dataclass_defaults"],
            "source_sha256": sources(root, initial),
            "python": sys.version,
            "package_versions": package_versions(),
        }
    artifacts = {
        "config.json": result["config"],
        "modality.json": result["modalities"],
        "provenance.json": provenance,
    }
    payloads = {
        name: json.dumps(data, indent=2, sort_keys=True, default=serialize, allow_nan=False) + "\n"
        for name, data in artifacts.items()
    }
    output.mkdir()
    try:
        for name, payload in payloads.items():
            (output / name).write_text(payload, encoding="utf-8")
    except OSError:
        for name in payloads:
            (output / name).unlink(missing_ok=True)
        output.rmdir()
        raise
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--upstream-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new export directory")
    for name in INPUT_FLAGS.values():
        parser.add_argument("--" + name.replace("_", "-"), required=True)
    for name in OPTIONAL_FLAGS:
        parser.add_argument(
            "--" + name.replace("_", "-"), action="store_true" if name == "save_only_model" else "store"
        )
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="override a native launcher environment default")
    parser.add_argument("extra", nargs=argparse.REMAINDER, help="extra native arguments after --")
    args = parser.parse_args()
    try:
        print(prepare(args))
    except SystemExit as error:
        print(f"prepare_config: native parser exited ({error.code})", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"prepare_config: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
