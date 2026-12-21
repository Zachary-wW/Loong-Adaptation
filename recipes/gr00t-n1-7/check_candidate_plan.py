"""Check the LoongForge GR00T N1.7 example's printed development plan."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml


YAML_SHA256 = "0ced5db549a1f1f9b2e36f10407e1cc3291e285c47a88f8f8d8e7e318da1757b"
EFFECTIVE_SHA256 = "9ad2a01a4a40971fbb219a4b91c4b119ecb701b251213098d231b2ce8f27cc95"


def config_digest(value: dict) -> str:
    try:
        serialized = json.dumps(value, sort_keys=True, allow_nan=False)
    except TypeError as error:
        raise ValueError("expected JSON-compatible configuration values") from error
    return hashlib.sha256(serialized.encode()).hexdigest()


def check_yaml(config: Path) -> None:
    if config_digest(yaml.safe_load(config.read_text())) != YAML_SHA256:
        raise ValueError("GR00T N1.7 YAML differs from the frozen replay settings")


def check_plan(plan: object, *, default: bool) -> tuple[dict, dict]:
    if not isinstance(plan, dict) or plan.keys() != {"argv", "env"}:
        raise ValueError("expected a JSON object with argv and env")
    argv, env = plan["argv"], plan["env"]
    if (not isinstance(argv, list) or len(argv) < 2
            or any(not isinstance(arg, str) or "\x00" in arg for arg in argv)
            or not argv[0] or not argv[1].endswith("/loongforge/train.py")):
        raise ValueError("argv must begin with the interpreter and loongforge/train.py")
    try:
        train_entry = Path(argv[1]).resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError("argv must point to an existing loongforge/train.py") from error
    if train_entry.parts[-2:] != ("loongforge", "train.py") or not train_entry.is_file():
        raise ValueError("argv must point to an existing loongforge/train.py")
    if not isinstance(env, dict) or any(not isinstance(value, str) for value in env.values()):
        raise ValueError("env must be a mapping of environment names to strings")

    if "GROOT_NATIVE_ROOT" in env:
        raise ValueError("use data.native_gr00t_root for the native checkout")

    stop_step = 10000 if default else 30
    expected = {
        "--model-name": "gr00t_n1_7",
        "--training-phase": "sft",
        "--dataset-strategy": "gr00t_n1_7",
        "--dataset-format": "lerobot_datasets",
        "--video-backend": "torchcodec",
        "--seed": "42",
        "--per-device-batch-size": "32",
        "--gradient-accumulation-steps": "1",
        "--num-workers": "4",
        "--dataloader-multiprocessing-context": "fork",
        "--distributed-strategy": "ddp",
        "--dtype": "bfloat16",
        "--optimizer": "AdamW",
        "--weight-decay-grouping": "bias_norm",
        "--weight-decay": "1e-5",
        "--adam-beta1": "0.9",
        "--adam-beta2": "0.999",
        "--adam-eps": "1e-8",
        "--clip-grad": "1.0",
        "--lr-base": "1e-4",
        "--train-iters": str(stop_step),
        "--lr-decay-iters": "10000",
        "--lr-warmup-iters": "500",
        "--lr-decay-style": "cosine",
        "--save-interval": "1000",
        "--log-interval": "1",
    }
    bindings = ("--pretrained-checkpoint", "--dataset-path", "--output-dir")
    options = {option: [] for option in (*expected, *bindings, "--config-file")}
    asset_paths = {
        "data.relative_stats_path": Path.is_file,
        "data.modality_config_path": lambda path: path.suffix == ".py" and path.is_file(),
        "data.native_gr00t_root": lambda path: (path / "gr00t").is_dir(),
        "data.cosmos_processor_path": Path.is_dir,
        "model.model_name": Path.is_dir,
    }
    strict_option = "model.strict_determinism"
    overrides: dict[str, str] = {}
    arguments = iter(argv[2:])
    for arg in arguments:
        option, separator, value = arg.partition("=")
        if option in {"-h", "--help", "--", "--resume"}:
            raise ValueError(f"{option} is incompatible with a fresh training plan")
        if option in options:
            if not separator:
                value = next(arguments, "")
                if not value or value.startswith("-"):
                    raise ValueError(f"expected a value for {option}")
            options[option].append(value)
            continue
        if not separator or (option != strict_option and option not in asset_paths):
            raise ValueError(f"unsupported training argument or override: {option}")
        if option in overrides:
            raise ValueError(f"expected at most one {option} override")
        overrides[option] = value
    config_values = options["--config-file"]
    config_error = "expected exactly one --config-file pointing to the GR00T N1.7 YAML in the training checkout"
    if len(config_values) != 1:
        raise ValueError(config_error)
    try:
        config = Path(config_values[0]).resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError(config_error) from error
    if config != train_entry.parents[1] / "configs/models/gr00t_n1_7/gr00t_n1_7.yaml" or not config.is_file():
        raise ValueError(config_error)
    for option, value in expected.items():
        if options[option] != [value]:
            raise ValueError(f"expected exactly one {option} {value}")
    for option in bindings:
        supplied = options[option]
        if len(supplied) != 1 or not supplied[0].strip() or supplied[0].startswith("--"):
            raise ValueError(f"expected exactly one nonempty {option} binding")
    if overrides.pop(strict_option, None) != (None if default else "true"):
        raise ValueError("model.strict_determinism does not match the requested mode")
    for key, raw_value in overrides.items():
        path_error = f"{key} must point to an existing absolute path of the required asset type"
        try:
            value = yaml.safe_load(raw_value)
            valid = (isinstance(value, str) and "${" not in value and "\x00" not in value
                     and Path(value).is_absolute() and asset_paths[key](Path(value)))
        except (yaml.YAMLError, OSError) as error:
            raise ValueError(path_error) from error
        if not valid:
            raise ValueError(path_error)
        overrides[key] = value
    if not default and env.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("strict plan requires CUBLAS_WORKSPACE_CONFIG=:4096:8")
    effective_bindings = {
        "training": {
            "config_file": config_values[0],
            "pretrained_checkpoint": options["--pretrained-checkpoint"][0],
            "dataset_path": options["--dataset-path"][0],
            "output_dir": options["--output-dir"][0],
            "train_iters": stop_step,
        },
        "model": {"strict_determinism": not default, "model_name": "/inputs/Cosmos-Reason2-2B"},
        "data": {
            "relative_stats_path": "/inputs/derived-stats/relative_stats.json",
            "modality_config_path": None,
            "native_gr00t_root": None,
            "cosmos_processor_path": "/inputs/Cosmos-Reason2-2B",
        },
    }
    for name, value in overrides.items():
        section, key = name.split(".", 1)
        effective_bindings[section][key] = value
    result = {"mode": "default" if default else "strict", "stop_step": stop_step,
              "schedule_steps": 10000, "warmup_steps": 500}
    return result, effective_bindings


def check_effective_config(sections: dict, bindings: dict) -> str:
    """Verify the resolved Torch settings and compare caller-controlled fields."""
    if sections.keys() != bindings.keys():
        raise ValueError("expected resolved training, model and data sections")
    frozen = {}
    for section, settings in sections.items():
        values = settings.copy()
        for key, expected in bindings[section].items():
            if key not in values or values.pop(key) != expected:
                raise ValueError(f"unexpected effective {section}.{key}")
        frozen[section] = values
    digest = config_digest(frozen)
    if digest != EFFECTIVE_SHA256:
        raise ValueError(f"effective GR00T replay settings changed ({digest})")
    return digest


def resolve_effective(plan: dict, checkout: Path) -> dict:
    # Only run this for a reviewed checkout and interpreter.
    code = """
from dataclasses import asdict
import json
import sys

sys.path.insert(0, sys.argv.pop(1))
from loongforge.training.torch_args import parse_train_args

settings = parse_train_args()
print("GR00T_EFFECTIVE " + json.dumps(dict(zip(("training", "model", "data"), map(asdict, settings)))))
"""
    args = plan["argv"]
    env = os.environ.copy()
    env.update(plan["env"])
    env.pop("GROOT_NATIVE_ROOT", None)
    env["CUDA_VISIBLE_DEVICES"] = ""
    response = subprocess.run(
        [args[0], "-IB", "-c", code, str(checkout), *args[2:]], cwd=checkout, env=env,
        text=True, capture_output=True, check=True, timeout=60,
    )
    prefix = "GR00T_EFFECTIVE "
    reports = [line.removeprefix(prefix) for line in response.stdout.splitlines() if line.startswith(prefix)]
    if len(reports) != 1:
        raise ValueError("LoongForge parser did not report one effective configuration")
    return json.loads(reports[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--default", action="store_true", help="check the default 10,000-update plan")
    parser.add_argument("--effective", action="store_true",
                        help="verify frozen YAML and run the reviewed LoongForge parser on CPU")
    args = parser.parse_args()
    try:
        plan = json.load(sys.stdin)
        result, bindings = check_plan(plan, default=args.default)
        if args.effective:
            config = Path(bindings["training"]["config_file"]).resolve()
            check_yaml(config)
            checkout = Path(plan["argv"][1]).resolve().parents[1]
            result["effective_sha256"] = check_effective_config(resolve_effective(plan, checkout), bindings)
    except subprocess.CalledProcessError as error:
        parser.error(f"LoongForge parser failed: {error.stderr.strip()}")
    except (ValueError, OSError, subprocess.TimeoutExpired, yaml.YAMLError) as error:
        parser.error(str(error))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
