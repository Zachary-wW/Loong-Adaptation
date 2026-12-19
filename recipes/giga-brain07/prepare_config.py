"""Read a GigaBrain A2D launch recipe without running its shell or Python code."""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import re
import shlex
from pathlib import Path

from stage_binding import PROJECT_ROOT, load_task_input, plan_inputs_for, validate_config_bytes, validate_launch
from provenance import output_path, strict_json
from task import TaskError
from task.preflight import overlaps

KNOBS = ("GB0_BATCH_SIZE", "GB0_MAX_STEPS", "GB0_AC_N")
DEFAULT = "giga_brain_0_07_a2d_finetune"


def launcher_config(source, overrides):
    """Only literal assignments and the reference launcher's default expansion."""
    settings = dict(overrides)
    seen = set()
    entry = None
    for raw in source.replace("\\\n", " ").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if re.match(r"(?:if|elif|case|while|until|for|select|function)\b|\w+\s*\(\s*\)", line):
            raise ValueError("cannot statically resolve launcher control flow")
        if re.match(r"unset\s", line) and any(name in shlex.split(line, comments=True) for name in KNOBS):
            raise ValueError("cannot resolve unset launcher settings")
        if "scripts/train.py" in line and not line.startswith("echo "):
            parts = shlex.split(line, comments=True)
            index = parts.index("scripts/train.py")
            if entry or parts[index + 1:index + 2] != ["--config"] or len(parts) != index + 3:
                raise ValueError("ambiguous native launch or unsupported CLI overrides")
            match = re.fullmatch(r"configs\.(\w+)\.config", parts[-1])
            if not match:
                raise ValueError("unsupported --config module")
            entry = match[1]
        for name in KNOBS:
            if not re.search(rf"\b{name}=", line):
                continue
            parts = shlex.split(line, comments=True)
            if parts[:1] != ["export"]:
                raise ValueError(f"expected an explicit export for {name}")
            parts.pop(0)
            if entry or name in seen or len(parts) != 1 or not parts[0].startswith(name + "="):
                raise ValueError(f"ambiguous launcher setting for {name}")
            seen.add(name)
            value = parts[0].split("=", 1)[1]
            default = re.fullmatch(r"\$\{" + name + r":-([0-9]+|off|none)\}", value)
            if default:
                settings[name] = settings.get(name) or default[1]
            elif re.fullmatch(r"[0-9]+|off|none", value):
                settings[name] = value
            else:
                raise ValueError(f"unsupported launcher expression for {name}")
    if not entry:
        raise ValueError("missing native --config entry")
    return entry, settings


def parse_config(source, env):
    """Interpret the small subset of expressions used by the native A2D config."""
    names = {}

    def read(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return names[node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            items = [read(v) for v in node.elts]
            return tuple(items) if isinstance(node, ast.Tuple) else items
        if isinstance(node, ast.Dict):
            return {read(k): read(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.Subscript) and ast.unparse(node.value) == "os.environ":
            return env[read(node.slice)]
        if isinstance(node, ast.Call):
            func = ast.unparse(node.func)
            if func in ("dict", "list", "str", "int", "os.environ.get"):
                call = {"dict": dict, "list": list, "str": str, "int": int,
                        "os.environ.get": env.get}[func]
                return call(*(read(a) for a in node.args),
                            **{k.arg: read(k.value) for k in node.keywords})
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("strip", "lower"):
                if not node.args and not node.keywords:
                    return getattr(str, node.func.attr)(read(node.func.value))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.NotIn):
            return read(node.left) not in read(node.comparators[0])
        if isinstance(node, ast.IfExp):
            return read(node.body if read(node.test) else node.orelse)
        if isinstance(node, ast.BinOp):
            left, right = read(node.left), read(node.right)
            if isinstance(node.op, ast.Pow) and left == 10 and right in range(13):
                return left ** right
            if isinstance(node.op, ast.Mod) and isinstance(left, str) and left.endswith("%s"):
                return left[:-2] + str(right)
        raise ValueError(f"unsupported config expression at line {node.lineno}")

    for stmt in ast.parse(source).body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        if isinstance(stmt, ast.Import) and ast.unparse(stmt) == "import os":
            continue
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            names[stmt.targets[0].id] = read(stmt.value)
        else:
            raise ValueError(f"unsupported config statement at line {stmt.lineno}")
    config = names["config"]
    betas = config["optimizers"]["betas"]
    if isinstance(betas, tuple):
        config["optimizers"]["betas"] = ["__tuple__", *betas]
    return config


def trainer_seed(source):
    for cls in ast.parse(source).body:
        if isinstance(cls, ast.ClassDef) and cls.name == "Trainer":
            for method in cls.body:
                if isinstance(method, ast.FunctionDef) and method.name == "__init__":
                    args = method.args
                    for arg, default in zip(reversed(args.args), reversed(args.defaults)):
                        if arg.arg == "seed":
                            return ast.literal_eval(default)
    raise ValueError("cannot resolve native Trainer seed")


def plans(reference, steps=None, batch=None, world=None):
    validate_launch(reference)
    native = reference["train"]["max_steps"]
    steps = native if steps is None else steps
    if type(native) is not int or type(steps) is not int or not 0 < steps <= native:
        raise ValueError("step window must be inside the native schedule")
    performance = copy.deepcopy(reference)
    performance["train"]["max_steps"] = steps
    if world is not None:
        if world < 1:
            raise ValueError("world size must be positive")
        performance["launch"]["gpu_ids"] = list(range(world))
        for section, key in (("train", "world_size"), ("launch", "world_size"), ("launch", "num_processes")):
            if key in performance[section]:
                performance[section][key] = world
    if batch is not None:
        if batch < 1:
            raise ValueError("batch size must be positive")
        performance["dataloaders"]["train"]["batch_size_per_gpu"] = batch
    precision = copy.deepcopy(performance)
    precision["train"]["checkpoint_interval"] = steps
    loader = precision["dataloaders"]["train"]
    loader.update(num_workers=0, persistent_workers=False)
    if "prefetch_factor" in loader:
        loader["prefetch_factor"] = None
    loader["transform"]["image_cfg"]["enable_image_aug"] = False
    return {"precision": precision, "performance": performance}


def differences(before, after, prefix=""):
    if isinstance(before, dict) and isinstance(after, dict):
        for key in after:
            yield from differences(before.get(key), after[key], prefix + "." + key)
    elif before != after:
        yield {"field": prefix.lstrip("."), "reference": before, "planned": after}


def prepare(args):
    sources = load_task_input(args.task)
    inputs = plan_inputs_for(sources)
    repo = inputs["giga-brain-0"]
    dest = output_path(args.output)
    if dest.exists() or dest.is_symlink():
        raise ValueError("expected a fresh output directory")
    launcher = args.launcher or repo / "scripts/run_train_07.sh"
    if not args.launcher and not launcher.exists():
        matches = [path for path in sorted((repo / "scripts").glob("*.sh"))
                   if f"configs.{DEFAULT}.config" in path.read_text()]
        if len(matches) > 1:
            raise ValueError("multiple A2D launchers found, select --launcher")
        if matches:
            launcher = matches[0]
    files = {}

    def read(path):
        raw = path.read_bytes()
        files[str(path.resolve())] = hashlib.sha256(raw).hexdigest()
        return raw.decode()

    overrides = {}
    for setting in args.set:
        name, _, value = setting.partition("=")
        if name not in KNOBS or name in overrides or not re.fullmatch(r"[0-9]+|off|none", value):
            raise ValueError("invalid or repeated --set")
        overrides[name] = value
    module, settings = DEFAULT, overrides
    if args.launcher or launcher.exists():
        module, settings = launcher_config(read(launcher), overrides)
    config_path = repo / "configs" / (module + ".py")
    env = dict(settings, GB0_PRETRAINED=str(sources.checkpoint), GB0_TOKENIZER=str(sources.tokenizer),
               GB0_FAST_TOKENIZER=str(inputs["fast_tokenizer"]), GB0_DATA_PATH_V30=str(sources.dataset),
               GB0_NORM_STATS=str(inputs["norm_stats"]), GB0_TRAIN_PROJECT_DIR=str(dest / "native-output"))
    config = parse_config(read(config_path), env)
    seed_source = "config"
    if "seed" not in config["train"]:
        seed_source = "Trainer.__init__"
        config["train"]["seed"] = trainer_seed(read(inputs["giga-train"] / "giga_train/trainers/trainer.py"))
    variants = plans(config, args.steps, args.batch_size, args.world_size)
    override_reasons = {}
    if args.explicit_next_token_prediction:
        models = config.get("models")
        if not isinstance(models, dict) or models.keys() != {"pretrained"}:
            raise ValueError("--explicit-next-token-prediction requires models with only pretrained")
        checkpoint = sources.checkpoint
        if models["pretrained"] != str(checkpoint) or ".." in checkpoint.parts:
            raise ValueError("models.pretrained must match the owner checkpoint path exactly, without '..'")
        checkpoint_config = checkpoint.resolve(strict=True) / "config.json"
        if checkpoint_config.is_symlink() or not checkpoint_config.is_file():
            raise ValueError("checkpoint config.json must be a regular file in the checkpoint directory")
        raw = checkpoint_config.read_bytes()
        field = "enable_next_token_prediction"
        checkpoint_settings = strict_json(raw)
        if not isinstance(checkpoint_settings, dict) or checkpoint_settings.get(field) is not True:
            raise ValueError(f"checkpoint config.json must explicitly set {field} to true")
        files[str(checkpoint_config)] = hashlib.sha256(raw).hexdigest()
        for variant in variants.values():
            variant["models"][field] = True
        override_reasons[f"models.{field}"] = (
            "Select native Trainer process_model to restore weight sharing using the checkpoint's existing true value."
        )
    steps = variants["precision"]["train"]["max_steps"]
    warmup = config["schedulers"]["warmup_steps"]
    audit = {"seed_source": seed_source, "launcher": str(launcher.resolve()) if launcher.exists() else None,
             "performance_window": {"steps": steps, "lr_warmup_steps": warmup,
                                    "post_warmup_steps": max(0, steps - warmup)},
             "sources_sha256": files, "launcher_settings": settings, "requested_env": overrides,
             "changes": {k: list(differences(config, v)) for k, v in variants.items()}}
    if override_reasons:
        audit["override_reasons"] = override_reasons
    if any(overlaps(dest, path.resolve()) for path in (
        sources.recipe_root, sources.transplant_path, PROJECT_ROOT, args.task, sources.checkpoint,
        sources.base_env.parent.parent, sources.target_env.parent.parent, *inputs.values(),
    )):
        raise ValueError("output overlaps an immutable input")
    files_to_write = {name: (json.dumps(value, allow_nan=False, indent=2) + "\n").encode()
                      for name, value in {"reference": config, **variants, "audit": audit}.items()}
    validate_config_bytes(dest / "precision.json", sources, steps, files_to_write["precision"])
    dest.mkdir(parents=True, exist_ok=False)
    for name, raw in files_to_write.items():
        (dest / (name + ".json")).write_bytes(raw)
    print(json.dumps({"plans": str(dest), "steps": steps, "sources": list(files),
                      "batch_size_per_gpu": variants["precision"]["dataloaders"]["train"]["batch_size_per_gpu"],
                      "world_size": len(variants["precision"]["launch"]["gpu_ids"])}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--launcher", type=Path)
    parser.add_argument("--set", action="append", default=[], metavar="GB0_NAME=VALUE")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--world-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--explicit-next-token-prediction", action="store_true",
                        help="select native weight-sharing rebuild when checkpoint config.json "
                             "explicitly enables next-token prediction")
    try:
        prepare(parser.parse_args())
    except (TaskError, ValueError, OSError, SyntaxError, KeyError, TypeError) as exc:
        parser.error(str(exc))
