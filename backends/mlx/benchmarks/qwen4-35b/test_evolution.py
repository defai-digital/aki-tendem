import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evolution_study import CUDA_LANES, correct, read_plan, summarize
from fit_ranked_head import materialize


class EvolutionTests(unittest.TestCase):
    def test_frozen_cases_and_exact_grading(self):
        cases = read_plan()["cases"]
        self.assertEqual(len({tuple(c["request"]["token_ids"]) for c in cases}), 16)
        for text in ("12", "-2", "−2", "1.2", "1/2", "1e2", "2 then 3"):
            self.assertFalse(correct(text, 2), text)
        self.assertTrue(correct("Explanation. **2**.", 2))
        self.assertFalse(correct("922", "0922"))
        self.assertTrue(correct("時間是0922。", "0922"))
        for text in ('{"a":true}', '{"a":2,"a":1}', '{"a":1} and done'):
            self.assertFalse(correct(text, {"a": 1}), text)
        self.assertTrue(correct('{"a":1}', {"a": 1}))

    def test_screen_requires_per_domain_quality_and_complete_pairs(self):
        cases = [
            {"domain": d, "expected": 1, "request": {"max_new_tokens": 2}}
            for d in ("code", "math")
        ]
        rows = {
            (i, p, l): ([1], (10 if l == "fp8" else 20), None if l == "direct" else 1)
            for i in range(2)
            for p in range(2)
            for l in CUDA_LANES
        }
        run = lambda: summarize(rows, cases, CUDA_LANES, 2, lambda ids: str(ids[0]))
        self.assertTrue(
            json.loads(json.dumps(run()))["development_screen"]["fp8"]["screen_pass"]
        )
        rows[1, 0, "fp8"] = ([2], 10, 1)
        self.assertFalse(run()["development_screen"]["fp8"]["screen_pass"])
        del rows[0, 0, "direct"]
        with self.assertRaisesRegex(ValueError, "observations"):
            run()

    def test_wide_recipe_requires_affine_control(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "wide"
            with self.assertRaisesRegex(ValueError, "require"):
                materialize(Path(d), Path(d) / "basis", path, wide_candidates=True)
            self.assertFalse(path.exists())
