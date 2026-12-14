"""Keep model-specific task packages out of the common modules."""

from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CORE = ("task", "judge", "workflow", "goal", "delivery")
CORE_TEST_GROUPS = ("task/tests", "judge/tests", "workflow/tests")
RECIPE_ROOT = ROOT / "recipes"


def python_files(name: str):
    return sorted((ROOT / name).rglob("*.py"))


def recipe_roots():
    if not RECIPE_ROOT.is_dir():
        return []
    return sorted(
        path for path in RECIPE_ROOT.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )


def recipe_labels():
    labels = set()
    for recipe in recipe_roots():
        labels.add(recipe.name)
        for path in sorted(recipe.glob("*.yaml")) + sorted(recipe.glob("*.yml")):
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            for match in re.finditer(
                r"^(?:model|task_id|name)\s*:\s*['\"]?([^'\"#\n]+)",
                text,
                flags=re.MULTILINE,
            ):
                value = match.group(1).strip()
                if value:
                    labels.add(value)
    return labels


def recipe_import_aliases():
    aliases = set()
    for recipe in recipe_roots():
        aliases.add(recipe.name.casefold())
        for path in recipe.rglob("*.py"):
            aliases.add(path.stem.casefold())
    return aliases


def marker_pattern(label: str):
    chunks = re.findall(r"[A-Za-z]+|\d+", label)
    if not chunks or len("".join(chunks)) < 4:
        return None
    return re.compile(r"[-_. ]*".join(map(re.escape, chunks)), re.IGNORECASE)


def imported_names(node: ast.AST):
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        return [node.module or ""]
    return []


def import_is_recipe_specific(name: str, aliases: set[str]) -> bool:
    parts = [part.casefold() for part in name.split(".") if part]
    if not parts:
        return False
    if parts[0] == "recipes":
        return True
    return parts[0].replace("-", "_") in {
        alias.replace("-", "_") for alias in aliases
    }


class BoundaryTests(unittest.TestCase):
    def test_core_does_not_import_recipe_packages(self):
        aliases = recipe_import_aliases()
        for path in (item for name in CORE for item in python_files(name)):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                for name in imported_names(node):
                    self.assertFalse(
                        import_is_recipe_specific(name, aliases),
                        f"core module imports a model task package: {path}: {name}",
                    )

    def test_core_does_not_name_a_recipe(self):
        patterns = [
            pattern for label in recipe_labels()
            if (pattern := marker_pattern(label)) is not None
        ]
        for path in (item for name in CORE for item in python_files(name)):
            text = path.read_text(encoding="utf-8")
            for pattern in patterns:
                self.assertIsNone(
                    pattern.search(text),
                    f"model-specific name in core: {path}: {pattern.pattern}",
                )

    def test_core_tests_do_not_reference_recipe_paths(self):
        relative_paths = {
            recipe.relative_to(ROOT).as_posix()
            for recipe in recipe_roots()
        }
        for name in CORE_TEST_GROUPS:
            for path in sorted((ROOT / name).rglob("*.py")):
                text = path.read_text(encoding="utf-8")
                for recipe_path in relative_paths:
                    self.assertNotIn(
                        recipe_path,
                        text,
                        f"core test depends on a recipe: {path}: {recipe_path}",
                    )


if __name__ == "__main__":
    unittest.main()
