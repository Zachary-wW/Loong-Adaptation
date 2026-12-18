"""Inspect the target checkout without executing any candidate code."""
import argparse
import json
from pathlib import Path


KEY = "giga_brain07"


def inspect_layout(root):
    split = root / "loongforge/models/embodied/registry.py"
    legacy = root / "loongforge/embodied/model/registry.py"
    if split.is_file():
        model, data = split.parent, root / "loongforge/data/embodied"
        examples = root / "examples"
        registries = ("loongforge/models/catalog.py", "loongforge/data/embodied/registry.py")
        shared = ("loongforge/engines/torch/optimizer/lr_scheduler.py",
                  "loongforge/training/torch_args.py",
                  "loongforge/data/embodied/datasets/lerobot_dataset.py")
    elif legacy.is_file():
        model, data = legacy.parent, root / "loongforge/embodied/data/datasets"
        examples = root / "examples/embodied"
        registries = ("loongforge/embodied/train/config_map.py",)
        shared = ()
    else:
        raise ValueError("cannot identify the target model registry, inspect the checkout layout")
    roots = {"model": model, "data": data, "config": root / "configs/models", "example": examples}
    for path in roots.values():
        if not path.is_dir() or path.resolve() != path:
            raise ValueError(f"missing or aliased component root: {path}")
    peers = sorted(p.name for p in model.iterdir()
                   if p.is_dir() and p.name != KEY and p.name.isidentifier()
                   and not p.name.startswith("_") and (data / p.name).is_dir()
                   and (roots["config"] / p.name).is_dir() and (examples / p.name).is_dir())
    paths = {str((directory / KEY).relative_to(root)): role for role, directory in roots.items()}
    for names, role in ((registries, "registration"), (shared, "shared")):
        for name in names:
            if (root / name).is_file():
                paths[name] = role
    paths["WORK_LOG.md"] = "log"
    return {"model_key": KEY, "reference_packages": peers, "paths": paths}


def placement_for(sources):
    suggested = inspect_layout(sources.transplant_path.resolve(strict=True))
    paths = suggested["paths"]
    landing = next(path for path, role in paths.items() if role == "model")
    if sources.landing_dir != landing:
        raise ValueError(f"landing_dir conflicts with the inspected model package, expected {landing}")
    authorized = [landing, *sources.extra_write_paths, "WORK_LOG.md"]
    unknown = sorted(set(authorized) - paths.keys())
    if unknown:
        raise ValueError(f"unclassified extra_write_paths require layout review: {unknown}")
    return {**suggested, "paths": {name: paths[name] for name in authorized}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(inspect_layout(args.target.resolve(strict=True)), indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
