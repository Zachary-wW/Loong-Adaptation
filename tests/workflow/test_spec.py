"""Workflow spec tests for formal candidate launch confinement."""

import unittest

from goal.workflow.spec import compile_spec


def binding(kind="local_fixture", launcher="/srv/loong-adaptation/candidate-launcher"):
    value = {
        "root": "/srv/loong-adaptation/judge",
        "run_id": "test-01",
        "run_dir": "/srv/loong-adaptation/judge/runs/test-01",
        "frozen": "/srv/loong-adaptation/frozen/test-01",
        "python": "/usr/bin/python3",
        "entry": "/srv/loong-adaptation/source/goal/workflow/__main__.py",
        "wall_ms": 1000,
        "engine": "codex",
        "checks": ["functional", "data", "numerics"],
        "repair_limit": 1,
        "evidence_kind": kind,
    }
    if kind == "official_target":
        value["target_bridge"] = {"isolation": {"launcher": launcher}}
    return value


class SpecTests(unittest.TestCase):
    def test_both_formal_goals_use_operator_launcher(self):
        spec = compile_spec(binding("official_target"))
        goals = [node for node in spec["nodes"] if node["kind"] == "goal"]
        self.assertEqual([node["id"] for node in goals],
                         ["adaptation-goal", "precision-goal"])
        self.assertTrue(all(node["launcher"] == ["/srv/loong-adaptation/candidate-launcher"]
                            for node in goals))

    def test_fixture_goals_do_not_claim_formal_launcher(self):
        goals = [node for node in compile_spec(binding())["nodes"] if node["kind"] == "goal"]
        self.assertTrue(all("launcher" not in node for node in goals))

    def test_formal_goal_requires_canonical_launcher(self):
        with self.assertRaisesRegex(ValueError, "operator launcher"):
            compile_spec(binding("official_target", ""))
        with self.assertRaisesRegex(ValueError, "absolute canonical"):
            compile_spec(binding("official_target", "relative/launcher"))


if __name__ == "__main__":
    unittest.main()
