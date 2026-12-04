import unittest

from calibrate import PARENT
from projection_quality import extract, numeric

try:
    import torch
    from fit_projection import evaluate, examples, solve

    missing = None
except ModuleNotFoundError as error:
    if error.name not in {"numpy", "safetensors", "torch"}:
        raise
    missing = error.name


try:
    from projection_results import compare, counterbalanced

    missing_results = None
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    missing_results = error.name


class ProjectionTest(unittest.TestCase):
    @unittest.skipIf(missing, f"missing optional training dependency: {missing}")
    def test_transition_alignment(self):
        book = torch.eye(2)
        row = {
            "ids": [1, 0],
            "transition": [0.6, 0.5],
            "edge": [0.5, 0.6],
            "unary": [0, 0],
            "gold": 1,
            "proposal": 0,
        }
        batch = examples([{"decisions": [row, dict(row, gold=4)]}], book)
        self.assertEqual(evaluate(batch, torch.zeros(2))["covered_decisions"], 1)
        delta = solve(batch, 0.05)
        self.assertTrue(torch.all(delta.abs() <= 0.4))
        self.assertEqual(evaluate(batch, delta)["recovered"], 1)
        with self.assertRaisesRegex(ValueError, "replay"):
            examples([{"decisions": [dict(row, transition=[0.1, 0.1])]}], book)

    @unittest.skipIf(
        missing_results, f"missing optional results dependency: {missing_results}"
    )
    def test_paired_throughput_and_repeatability(self):
        items = [
            {"domain": d, "id": str(i)}
            for i in range(12)
            for d in ("coding", "math", "chat")
        ]

        def lane(draft, ns, rounds):
            return {
                "plan_sha256": "p",
                "target_index_sha256": "t",
                "engine_sha256": "e",
                "draft_sha256": draft,
                "cases": [
                    dict(item, token_ids=[4], elapsed_ns=ns, dflash2={"rounds": rounds})
                    for item in items
                ],
            }

        inputs = {
            "plan": {"cases": items, "target_index_sha256": "t"},
            "before": lane(PARENT, 12, 3),
            "after": lane(PARENT, 10, 3),
            "candidate": lane("c", 10, 2),
            "direct": lane(None, 14, 0),
            "receipt": {
                "candidate_sha256": "c",
                "parent_sha256": PARENT,
                "target_index_sha256": "t",
            },
            "plan_hash": "p",
        }
        report = compare(**inputs)
        self.assertAlmostEqual(report["paired_throughput_change_pct"], 10)
        self.assertEqual(report["match_direct"]["candidate"], 36)
        paired = []
        for index in range(len(items)):
            for pass_id in range(2):
                for order in range(2):
                    lane_id = (index + pass_id + order) % 2
                    paired.append(
                        dict(
                            index=index,
                            order=order,
                            lane=lane_id,
                            token_ids=[4],
                            elapsed_ns=10 if lane_id else 11,
                            rounds=2 if lane_id else 3,
                            **{"pass": pass_id},
                        )
                    )
        result = counterbalanced(paired, inputs["before"], inputs["candidate"])
        self.assertAlmostEqual(result["paired_change_pct"], 10)
        with self.assertRaisesRegex(ValueError, "missing"):
            counterbalanced(paired[:-1], inputs["before"], inputs["candidate"])
        inputs["after"]["cases"][0]["token_ids"] = [1]
        with self.assertRaisesRegex(ValueError, "reproducible"):
            compare(**inputs)

    def test_quality_requires_final_number_and_accepts_open_fences(self):
        self.assertTrue(numeric("Therefore the amount is $1,250.", "1250"))
        self.assertFalse(numeric("1250 was spent, so the remaining total is", "1250"))
        self.assertFalse(numeric("1250 + 2 = 1252.", "1250"))
        self.assertEqual(extract("```python\ndef f(): return 1"), "def f(): return 1")
