"""Verify Judge metric coverage and exact decimal comparisons."""

import unittest

from judge.checks import extrema, metric_rows, numeric_result
from judge.model import Status
from task import TaskError


class JudgeNumericsTest(unittest.TestCase):
    def contract(self, *, inclusive=True, base_count=1, target_count=1):
        return {
            "training": {"start_step": 2, "steps": 1, "world_size": 1},
            "metrics": {"native residual": {"required": True}},
            "comparison": {
                "base_repetitions": base_count, "target_repetitions": target_count,
                "rule": {"kind": "absolute_difference", "metric": "native residual",
                         "atol": 0.01, "inclusive": inclusive},
            },
        }

    def compare(self, bases, targets, *, inclusive=True):
        contract = self.contract(inclusive=inclusive, base_count=len(bases), target_count=len(targets))
        base, target = {}, {}
        for values, repetitions in ((bases, base), (targets, target)):
            for value in values:
                raw = b'{"step":2,"rank":0,"metrics":{"native residual":' + value + b'}}'
                extrema(repetitions, metric_rows(raw, contract))
        return numeric_result(contract, base, target)

    def test_exact_boundary_and_value_just_beyond_it(self):
        inclusive = self.compare([b"1"], [b"0.99"])
        strict = self.compare([b"1"], [b"0.99"], inclusive=False)
        self.assertEqual(inclusive.status, Status.PASS)
        self.assertEqual(strict.status, Status.FAIL)
        self.assertEqual(strict.metrics["max_absolute_difference"], "1/100")
        self.assertEqual(self.compare([b"1"], [b"0.989999999999999999"]).status, Status.FAIL)

    def test_all_repetitions_contribute_when_counts_differ(self):
        for base, target in (([b"1", b"1.25"], [b"1"]), ([b"1"], [b"1", b"0.75"])):
            with self.subTest(base=base, target=target):
                verdict = self.compare(base, target)
                self.assertEqual(verdict.status, Status.FAIL)
                self.assertEqual(verdict.metrics["max_absolute_difference"], "1/4")
                self.assertEqual(verdict.metrics["base_repetitions"], len(base))
                self.assertEqual(verdict.metrics["target_repetitions"], len(target))

    def test_unusable_metric_rows(self):
        valid = b'{"step":2,"rank":0,"metrics":{"native residual":1}}'
        for raw in (
            b"", valid + b"\n" + valid, valid.replace(b'"rank":0', b'"rank":1'),
            valid.replace(b'"native residual":1', b'"unknown":1'),
            valid.replace(b'"native residual":1', b""),
            *(valid.replace(b":1", b":" + scalar) for scalar in (b"NaN", b"[1]", b"true")),
            valid.replace(b'"step":2', b'"step":2,"step":2'),
        ):
            with self.subTest(raw=raw), self.assertRaises((TaskError, ValueError)):
                metric_rows(raw, self.contract())
