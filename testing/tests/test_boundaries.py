"""Keep model task packages out of the generic core."""

import ast
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CORE = ("task", "judge", "workflow")
FORBIDDEN = re.compile(r"giga[-_ ]?brain", re.IGNORECASE)


def python_files(name):
    return sorted((ROOT / name).rglob("*.py"))


class BoundaryTests(unittest.TestCase):
    def test_core_does_not_import_recipe_packages(self):
        for path in (item for name in CORE for item in python_files(name)):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    self.assertFalse(
                        name == "recipes" or name.startswith("recipes."),
                        f"core module imports a model task package: {path}: {name}",
                    )

    def test_core_does_not_name_gigabrain(self):
        for path in (item for name in CORE for item in python_files(name)):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(FORBIDDEN.search(text), f"model-specific name in core: {path}")

    def test_core_tests_do_not_reference_recipe_paths(self):
        for name in ("task/tests", "judge/tests", "workflow/tests"):
            for path in sorted((ROOT / name).rglob("*.py")):
                text = path.read_text(encoding="utf-8")
                self.assertNotIn("recipes/giga-brain07", text, f"core test depends on a recipe: {path}")


if __name__ == "__main__":
    unittest.main()
