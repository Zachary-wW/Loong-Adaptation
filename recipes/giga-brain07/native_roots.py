"""Bind the four native Python source roots used by the GigaBrain adapter."""

from pathlib import Path

NATIVE_ROOT_NAMES = ("giga-models", "giga-datasets", "giga-brain-0", "giga-train")
NATIVE_ROOT_ASSETS = frozenset("native-" + name for name in NATIVE_ROOT_NAMES)


def native_root_bindings(base_paths: list[dict]) -> dict[str, dict]:
    """Select the recipe's native roots from the pinned BASE identities."""
    selected = {}
    for binding in base_paths:
        name = Path(binding["path"]).name.removeprefix("native-")
        if name in NATIVE_ROOT_NAMES:
            asset = "native-" + name
            if asset in selected:
                raise ValueError(f"ambiguous BASE binding for {asset}")
            selected[asset] = dict(binding)
    if selected.keys() != NATIVE_ROOT_ASSETS:
        raise ValueError("GigaBrain requires four explicit native BASE source roots")
    return selected


def bound_native_roots(contract: dict) -> dict[str, dict]:
    """Use the explicit native assets and require their BASE identities to agree."""
    assets = contract["assets"]
    selected = {key: assets[key] for key in sorted(NATIVE_ROOT_ASSETS & assets.keys())}
    if not selected:
        return {}
    expected = native_root_bindings(contract["base_paths"])
    if selected.keys() != expected.keys() or any(
        (binding["path"], binding["sha256"]) != (expected[key]["path"], expected[key]["sha256"])
        for key, binding in selected.items()
    ):
        raise ValueError("GigaBrain native source assets must match the bound BASE paths and digests")
    return selected
