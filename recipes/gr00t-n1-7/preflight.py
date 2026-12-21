"""Check Isaac-GR00T dataset statistics without invoking the dataset factory."""

import argparse
import hashlib
import json
import math
import sys
from decimal import Decimal
from pathlib import Path


FIELDS = ("mean", "std", "min", "max", "q01", "q99")
FINGERPRINTS = "__fingerprints__"
FINGERPRINT_ERROR = (
    "relative_stats.json.__fingerprints__: native merge treats this metadata as an "
    "action group and raises KeyError('mean') for the observed fingerprint object"
)
COLUMN_DEFAULTS = {"state": "observation.state", "action": "action"}
EEF_WIDTHS = {"XYZ_ROT6D": 9, "XYZ_ROTVEC": 6}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"invalid JSON number {value}")


def require_object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label}: expected an object")
    return value


def read_json(path, sources, *, dataset=None, name=None):
    try:
        resolved = path.resolve(strict=True)
        if dataset is not None and not resolved.is_relative_to(dataset):
            raise ValueError("metadata path resolves outside the dataset")
        if not resolved.is_file():
            raise ValueError("expected a regular file")
        raw = resolved.read_bytes()
        data = json.loads(raw, object_pairs_hook=unique_object, parse_float=Decimal,
                          parse_constant=reject_constant)
        data = require_object(data, "root")
    except (OSError, ValueError, RuntimeError) as error:
        raise ValueError(f"{path}: {error}") from error
    sources[name or path.name] = {"path": str(resolved), "sha256": hashlib.sha256(raw).hexdigest()}
    return data


def array_values(value, shape, label):
    if shape:
        size, *remaining = shape
        if not isinstance(value, list) or len(value) != size:
            raise ValueError(f"{label}: expected array of shape {shape}")
        for index, entry in enumerate(value):
            yield from array_values(entry, remaining, f"{label}[{index}]")
        return
    try:
        finite = type(value) in (int, Decimal) and math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{label}: expected a finite number")
    yield value


def check_fields(stats, label, shape=None):
    stats = require_object(stats, label)
    for field in FIELDS:
        if field not in stats:
            raise ValueError(f"{label}.{field}: missing statistic")
    if shape is None:
        return
    values = {field: tuple(array_values(stats[field], shape, f"{label}.{field}"))
              for field in FIELDS}
    if any(value < 0 for value in values["std"]):
        raise ValueError(f"{label}.std: expected nonnegative values")
    for lower, upper in (("min", "max"), ("q01", "q99")):
        if any(low > high for low, high in zip(values[lower], values[upper])):
            raise ValueError(f"{label}: {lower} exceeds {upper} at the same array position")


def configured_groups(config, modality):
    group = require_object(config.get(modality), f"modality config.{modality}")
    keys = group.get("modality_keys")
    if (not isinstance(keys, list) or not keys
            or any(not isinstance(key, str) or not key for key in keys)
            or len(set(keys)) != len(keys)):
        raise ValueError(f"{modality}.modality_keys: expected unique nonempty group names")
    indices = group.get("delta_indices")
    if not isinstance(indices, list) or not indices or any(type(i) is not int for i in indices):
        raise ValueError(f"{modality}.delta_indices: expected a nonempty integer list")
    return keys, indices


def group_widths(modality, keys, modality_meta, features, stats):
    groups = require_object(modality_meta.get(modality), f"modality.json.{modality}")
    widths = {}
    for key in keys:
        label = f"modality.json.{modality}.{key}"
        group = require_object(groups.get(key), label)
        column = group.get("original_key")
        if column is None:
            column = COLUMN_DEFAULTS[modality]
        if not isinstance(column, str) or column not in features:
            raise ValueError(f"{label}.original_key: unknown info.json feature {column!r}")
        shape = require_object(features[column], f"info.json.features.{column}").get("shape")
        if (not isinstance(shape, list) or len(shape) != 1
                or type(shape[0]) is not int or shape[0] <= 0):
            raise ValueError(f"info.json.features.{column}.shape: expected a flat feature")
        start, end = group.get("start"), group.get("end")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= shape[0]:
            raise ValueError(f"{label}: expected 0 <= start < end <= feature width {shape[0]}")
        check_fields(stats.get(column), f"stats.json.{column}", shape)
        # The native loader slices every field of a consumed absolute-statistics column.
        for field, value in stats[column].items():
            if not isinstance(value, list):
                raise ValueError(f"stats.json.{column}.{field}: expected a sliceable array")
        widths[key] = end - start
    return widths


def relative_shapes(config, state_indices, action_indices, state_widths, action_widths):
    specs = config["action"].get("action_configs")
    if specs is None:
        return {}
    if not isinstance(specs, list) or len(specs) != len(action_widths):
        raise ValueError("action.action_configs: expected one entry per modality key")
    shapes = {}
    for key, spec in zip(action_widths, specs):
        label = f"action.action_configs.{key}"
        spec = require_object(spec, label)
        rep, kind, fmt = (spec.get(field) for field in ("rep", "type", "format"))
        if (rep not in ("ABSOLUTE", "RELATIVE", "DELTA")
                or kind not in ("NON_EEF", "EEF")
                or fmt not in ("DEFAULT", "XYZ_ROT6D", "XYZ_ROTVEC")):
            raise ValueError(f"{label}: invalid native rep, type or format")
        if rep != "RELATIVE":
            continue
        state = spec.get("state_key")
        if state is not None and (not isinstance(state, str) or not state):
            raise ValueError(f"{label}.state_key: expected a nonempty group name or null")
        state = state or key
        if state not in state_widths:
            raise ValueError(f"{label}.state_key: missing reference state group {state!r}")
        width = action_widths[key]
        if width != state_widths[state]:
            raise ValueError(f"{label}: action width {width} differs from reference state width "
                             f"{state_widths[state]} for {state!r}")
        if state_indices[-1] != action_indices[0]:
            raise ValueError(f"{label}: final state delta_indices entry must equal the first action index")
        if kind == "EEF":
            expected = EEF_WIDTHS.get(fmt)
            if expected is None:
                raise ValueError(f"{label}: homogeneous-matrix relative stats are outside this flat-vector check")
            if width != expected:
                raise ValueError(f"{label}: EEF {fmt} requires width {expected}, got {width}")
        elif fmt != "DEFAULT":
            raise ValueError(f"{label}: relative NON_EEF requires DEFAULT format")
        if key == FINGERPRINTS:
            raise ValueError(f"{label}: reserved relative statistics metadata key")
        shapes[key] = [len(action_indices), width]
    return shapes


def inspect_inputs(dataset, config_path, sources):
    config = read_json(config_path, sources, name="modality_config")
    meta = dataset / "meta"
    info, modality, stats = (
        read_json(meta / f"{name}.json", sources, dataset=dataset)
        for name in ("info", "modality", "stats")
    )
    features = require_object(info.get("features"), "info.json.features")
    for column, feature in features.items():
        dtype = require_object(feature, f"info.json.features.{column}").get("dtype")
        if not isinstance(dtype, str):
            raise ValueError(f"info.json.features.{column}.dtype: expected a string")
        # generate_stats regenerates its cache when any float feature lacks these fields.
        if "float" in dtype:
            check_fields(stats.get(column), f"stats.json.{column}")
    state_keys, state_indices = configured_groups(config, "state")
    action_keys, action_indices = configured_groups(config, "action")
    state_widths = group_widths("state", state_keys, modality, features, stats)
    action_widths = group_widths("action", action_keys, modality, features, stats)
    shapes = relative_shapes(config, state_indices, action_indices, state_widths, action_widths)

    path = meta / "relative_stats.json"
    relative = {}
    if shapes or path.exists() or path.is_symlink():
        relative = read_json(path, sources, dataset=dataset)
    for key, shape in shapes.items():
        check_fields(relative.get(key), f"relative_stats.json.{key}", shape)
    unknown = relative.keys() - shapes.keys() - {FINGERPRINTS}
    if unknown:
        raise ValueError(f"relative_stats.json: undeclared groups or metadata: {sorted(unknown)!r}")
    return shapes, relative


def exact_json(value):
    # Encoding through float would round decimal tokens in the source statistics.
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        return "{" + ", ".join(f"{json.dumps(key)}: {exact_json(item)}"
                               for key, item in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(map(exact_json, value)) + "]"
    return json.dumps(value, allow_nan=False)


def write_derived(output, dataset, relative, sources):
    if ".." in output.parts or output.absolute().is_relative_to(dataset):
        raise ValueError("output must be a new directory outside the dataset")
    parent = output.parent.resolve(strict=True)
    if any(ancestor.samefile(dataset) for ancestor in (parent, *parent.parents)):
        raise ValueError("output must be a new directory outside the dataset")
    destination = parent / output.name

    data = (exact_json({key: value for key, value in relative.items() if key != FINGERPRINTS})
            + "\n").encode("utf-8")
    provenance = {
        "sources": sources,
        "removed_metadata": {FINGERPRINTS: relative[FINGERPRINTS]},
        "derived_relative_stats_sha256": hashlib.sha256(data).hexdigest(),
    }
    receipt = (exact_json(provenance) + "\n").encode("utf-8")
    destination.mkdir(mode=0o700)
    created = []
    try:
        for name, content in (("provenance.json", receipt), ("relative_stats.json", data)):
            path = destination / name
            with path.open("xb") as stream:
                created.append(path)
                stream.write(content)
    except OSError:
        for path in created:
            path.unlink()
        destination.rmdir()
        raise
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="LeRobot dataset root")
    parser.add_argument("--modality-config", type=Path, required=True,
                        help="Native configuration for one embodiment, exported as JSON")
    parser.add_argument("--derive-relative-stats", type=Path, metavar="NEW_OUTPUT_DIR",
                        help="Write a review copy and provenance in a new external directory")
    args = parser.parse_args()
    try:
        dataset = args.dataset.resolve(strict=True)
        sources = {}
        shapes, relative = inspect_inputs(dataset, args.modality_config, sources)
        result = {"relative_groups": shapes}
        if FINGERPRINTS in relative:
            print(FINGERPRINT_ERROR, file=sys.stderr)
            if args.derive_relative_stats is None:
                return 1
        if args.derive_relative_stats is not None:
            if FINGERPRINTS not in relative:
                raise ValueError(f"relative_stats.json: no {FINGERPRINTS} metadata to remove")
            try:
                destination = write_derived(args.derive_relative_stats, dataset, relative, sources)
            except OSError as error:
                raise ValueError(f"output {args.derive_relative_stats}: {error}") from error
            result["derived_dir"] = str(destination)
        print(json.dumps(result))
    except (OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
