"""Check a frozen component plan against a candidate without importing its code."""

import ast
import os
import re
import stat
from pathlib import Path

from task import TaskError
from task.preflight import sha256_file
from task.schema import digest, fields, require, text


def inventory(root: Path) -> dict:
    """Inventory a quiescent workspace. Git administration is not training input."""
    require(root.is_dir() and root.resolve(strict=True) == root, "unsafe candidate directory")
    entries = {}

    def raise_error(error):
        raise error

    for directory, dirs, files in os.walk(root, onerror=raise_error):
        for name in dirs + files:
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if name == ".git" and directory == str(root):
                if name in dirs:
                    dirs.remove(name)
                continue
            info = path.lstat()
            require(name.casefold() != ".git", f"unsafe candidate entry: {relative}")
            mode = stat.S_IMODE(info.st_mode)
            if stat.S_ISDIR(info.st_mode):
                entries[relative] = {"kind": "directory", "mode": mode}
            else:
                require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
                        f"unsafe candidate entry: {relative}")
                entries[relative] = {"kind": "file", "mode": mode, "size": info.st_size,
                                     "sha256": sha256_file(path)}
    return entries


PACKAGES = {"model", "data", "config", "example"}
FILES = {"registration", "shared", "log"}


def validate_plan(task):
    plan = task["placement"]
    fields(plan, "placement", ("model_key", "paths"), ("reference_packages", "registration_value"))
    if "registration_value" in plan:
        require(text(plan["registration_value"], "placement.registration_value").isidentifier(),
                "placement.registration_value must be an identifier")
    require(re.fullmatch(r"[a-zA-Z_]\w*", text(plan["model_key"], "placement.model_key")),
            "placement.model_key must be a Python identifier")
    peers = plan.get("reference_packages", [])
    require(isinstance(peers, list) and all(isinstance(p, str) and p.isidentifier() for p in peers),
            "invalid placement.reference_packages")
    paths = plan["paths"]
    require(isinstance(paths, dict) and set(paths) == set(task["write_paths"])
            and len(paths) == len(task["write_paths"]),
            "placement paths must match write_paths exactly")
    require(paths.get(task["landing_dir"]) == "model", "landing_dir must be a model package")
    for name, role in paths.items():
        path = Path(name)
        require(isinstance(role, str) and role in PACKAGES | FILES, f"unknown placement role for {name}")
        require(path.parts and not path.is_absolute() and ".." not in path.parts and
                path.as_posix() == name and ".git" not in path.parts, f"unsafe placement path: {name}")
        require(not any(parent.as_posix() in paths for parent in path.parents),
                f"overlapping placement paths: {name}")
        if role in FILES:
            require(path.suffix == (".md" if role == "log" else ".py"), f"expected {role} file: {name}")


def _python(path):
    try:
        return ast.parse(path.read_bytes(), filename=str(path))
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise TaskError(f"cannot inspect candidate Python {path}: {exc}") from exc


def _registry(tree, key, registration_value=None):
    """Compare the existing AST after removing narrowly defined additions for this key."""
    def matches(node):
        return (isinstance(node, ast.Constant) and node.value == key or
                isinstance(node, ast.Attribute) and node.attr == key.upper())

    def lazy_builder(node):
        if (not isinstance(node, ast.FunctionDef) or key not in node.name or node.decorator_list
                or node.args.defaults or node.args.kw_defaults or len(node.body) != 2):
            return False
        load, result = node.body
        return (isinstance(load, ast.ImportFrom) and key in (load.module or "").split(".")
                and isinstance(result, ast.Return) and isinstance(result.value, ast.Name)
                and result.value.id in {n.asname or n.name for n in load.names}
                and not any(isinstance(n, ast.Call) for n in ast.walk(node)))

    class Registration(ast.NodeTransformer):
        def visit_Dict(self, node):
            kept = []
            for k, v in zip(node.keys, node.values):
                if matches(k) and (isinstance(v, ast.Name) and key in v.id or
                                   isinstance(v, ast.Constant) and isinstance(v.value, str) or
                                   isinstance(v, ast.Dict) and all(
                                       isinstance(it, ast.Constant) and isinstance(it.value, str)
                                       for it in v.keys + v.values)):
                    continue
                kept.append((k, v))
            node.keys = [k for k, _ in kept]
            node.values = [v for _, v in kept]
            return self.generic_visit(node)

        def visit_Assign(self, node):
            if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == key.upper() and isinstance(node.value, ast.Constant)
                    and node.value.value == (registration_value or key)):
                return None
            return self.generic_visit(node)

        def visit_FunctionDef(self, node):
            if not lazy_builder(node):
                return self.generic_visit(node)

    return digest(ast.dump(Registration().visit(tree)))


def _normalized(value):
    return re.sub("[^a-z0-9]", "", value.lower())


def _shared_findings(tree, key):
    findings = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            findings.append("class " + node.name)
        if isinstance(node, (ast.If, ast.IfExp, ast.Match)):
            condition = node if isinstance(node, ast.Match) else node.test
            if _normalized(key) in _normalized(ast.unparse(condition)):
                findings.append("model-specific branch " + digest(ast.dump(node)))
    return sorted(findings)


class PlacementViolation(TaskError):
    """Actionable finding inside the authorized tree. Never a Judge verdict."""

    def __init__(self, signal, path, reason, line=None):
        super().__init__(reason)
        self.diagnostic = {"signal": signal, "path": path, "line": line}


def _check_component(root, name, role):
    path = root / name
    if role == "config" and path.suffix.lower() not in {".json", ".yaml", ".yml", ".toml", ".md"}:
        raise PlacementViolation("config_file", name, f"unexpected file in config package: {name}")
    if path.suffix.lower() != ".py":
        return False
    if role == "data" and (path.stem in {"model", "modeling", "policy"} or path.stem.startswith("modeling_")):
        raise PlacementViolation("misplaced_model", name, f"misplaced model file {name}, expected model package")
    if role == "model" and path.stem in {"dataset", "datasets", "sampler", "samplers"}:
        raise PlacementViolation("misplaced_data", name, f"misplaced data file {name}, expected data package")
    tree = _python(path)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            bases = {ast.unparse(base).split(".")[-1] for base in node.bases}
            model = (node.name.endswith(("Model", "Policy", "ForCausalLM"))
                     or "PreTrainedModel" in bases or "Module" in bases and any(
                         isinstance(fn, ast.FunctionDef) and fn.name == "forward" for fn in node.body))
            data = node.name.endswith(("Dataset", "Sampler")) or bool(bases & {"Dataset", "Sampler"})
            if model or data:
                expected = "model" if model else "data"
                if role != expected:
                    raise PlacementViolation("misplaced_" + expected, name,
                                             f"misplaced {node.name} in {name}:{node.lineno}, expected {expected} package",
                                             node.lineno)
    # A module containing only imports, metadata or comments cannot supply
    # the local implementation. Actual construction is verified by Judge.
    return path.name != "__init__.py" and any(
        isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) for node in tree.body
    )


def _protected(entries, paths):
    # Snapshot publication normalizes permissions. Preserve only executable semantics.
    protected = {}
    for name, entry in entries.items():
        path = Path(name)
        if any(path.is_relative_to(root) for root in paths):
            continue
        protected[name] = (entry["kind"], entry.get("sha256"),
                           entry["kind"] == "file" and bool(entry["mode"] & 0o111))
    return digest(protected)


def baseline(root, plan):
    entries = inventory(root)
    registrations = {}
    shared = {}
    for name, role in plan["paths"].items():
        kind = entries.get(name, {}).get("kind")
        if role in PACKAGES:
            require(kind in (None, "directory"), f"expected package directory: {name}")
        elif role == "log":
            require(kind in (None, "file"), f"expected log file: {name}")
        else:
            require(kind == "file", f"missing existing {role} file: {name}")
            if role == "registration":
                registrations[name] = _registry(_python(root / name), plan["model_key"],
                                                plan.get("registration_value"))
            if role == "shared":
                shared[name] = _shared_findings(_python(root / name), plan["model_key"])
    return {"protected": _protected(entries, plan["paths"]), "registrations": registrations, "shared": shared}


def verify(root, contract, entries=None):
    plan = contract["placement"]
    key, paths = plan["model_key"], plan["paths"]
    guard = contract["placement_baseline"]
    if entries is None:
        entries = inventory(root)
    require(_protected(entries, paths) == guard["protected"], "candidate changed outside placement paths")
    has_model = False
    findings = []
    for name, role in sorted(paths.items()):
        if role in FILES:
            if role == "log" and name not in entries:
                continue
            require(entries.get(name, {}).get("kind") == "file", f"missing or replaced {role} file: {name}")
            if role == "registration" and _registry(
                    _python(root / name), key, plan.get("registration_value")) != guard["registrations"][name]:
                findings.append(PlacementViolation("registration_scope", name, f"non-registration change in {name}"))
            if role == "shared" and _shared_findings(_python(root / name), key) != guard["shared"][name]:
                findings.append(PlacementViolation("shared_logic", name,
                                f"changed class inventory or model-specific branch in shared file {name}"))
            continue
        if name in entries:
            require(entries[name]["kind"] == "directory", f"expected package directory: {name}")
        files = sorted(p for p, item in entries.items() if p.startswith(name + "/") and item["kind"] == "file")
        for path in files:
            try:
                defined = _check_component(root, path, role)
                if name == contract["landing_dir"] and defined:
                    has_model = True
            except PlacementViolation as exc:
                findings.append(exc)
    # Finish structural checks before allowing any repair. Prefer a concrete
    # location over a missing implementation when the only model was misplaced.
    if findings:
        raise findings[0]
    if not has_model:
        name = contract["landing_dir"]
        raise PlacementViolation("missing_model", name, f"missing model implementation under {name}")
