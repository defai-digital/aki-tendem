"""Check paired sampling, full-horizon support and natural overlap."""
from collections import Counter
from pathlib import Path
import random
import tempfile
import unittest

from native_mixed_coverage import ARMS, BLOCK, build, read, sample_row


class MixedCoverageTest(unittest.TestCase):
    def test_edge_quotas_and_natural_overlap(self):
        # Exactly two eligible starts, including the last possible full block.
        mask = [0, 2, 2] + [1] * 15
        for quota in (0, 1, 2):
            marks = sample_row(mask, quota, random.Random(2))
            self.assertEqual(marks, {arm: {1, 2} for arm in ARMS})
        with self.assertRaisesRegex(ValueError, "horizon"):
            sample_row(mask[:-1], 1, random.Random(2))
        with self.assertRaises(ValueError):
            sample_row([0, 2, 0] + [1] * 18, 0, random.Random(2))

    def test_randomized_masks_keep_arm_sizes_horizon_and_coupling(self):
        rng = random.Random(0)
        for trial in range(3000):
            answer = rng.randint(BLOCK, 80)
            prompt = rng.randint(0, 5)
            starts = list(range(prompt, prompt + answer - BLOCK + 1))
            misses = sorted(rng.sample(starts, rng.randint(1, min(6, len(starts)))))
            mask = [0] * prompt + [2 if i in misses else 1 for i in range(prompt, prompt + answer)]
            forced = rng.randint(0, len(misses))
            marks = sample_row(mask, forced, random.Random(trial))
            ordinary, mixed = marks["ordinary"], marks["mixed25"]
            with self.subTest(trial=trial):
                self.assertEqual(len(ordinary), len(misses))
                self.assertEqual(len(mixed), len(misses))
                self.assertLessEqual(ordinary | mixed, set(starts))
                self.assertGreaterEqual(len(mixed & set(misses)), forced)
                self.assertLessEqual(len(mixed - ordinary), forced)
                width = len(starts)
                for i in ordinary | mixed:
                    self.assertIn(4 * (i - prompt) // width, (0, 1, 2, 3))

    def test_matched_family_budget_and_replay(self):
        rows = [{"id": f"{source}:{i}", "input_ids": list(range(41)),
                 "loss_mask": [0, 0, 2, 1, 2, 2] + [1] * 35}
                for source in ("ultrachat", "self-oss-instruct-sc2") for i in range(5)]
        cap = {"counts": {"code": 5, "chat": 5}, "parent_sha256": "test", "files": {"absent": "test"}}
        with tempfile.TemporaryDirectory() as tmp:
            a, b = [Path(tmp) / name for name in ("a", "b")]
            for work in (a, b):
                work.mkdir()
            manifest = build(rows, cap, a)
            self.assertEqual(manifest, build(rows, cap, b))
            totals = Counter()
            for src, ordinary, mixed in zip(rows, read(a / "ordinary.jsonl"), read(a / "mixed25.jsonl"), strict=True):
                for row in (ordinary, mixed):
                    self.assertEqual((row["id"], row["input_ids"]), (src["id"], src["input_ids"]))
                    mask = row["loss_mask"]
                    self.assertEqual(mask[:2], [0, 0])
                    self.assertEqual(mask[-15:], [1] * 15)
                    self.assertEqual(mask.count(2), 3)
                for arm, row in zip(ARMS, (ordinary, mixed)):
                    totals[arm] += sum(x == y == 2 for x, y in zip(src["loss_mask"], row["loss_mask"]))
            for family, stats in manifest["anchors_by_family"].items():
                self.assertEqual((stats["anchors_per_arm"], stats["forced_miss_slots"]), (15, 4))
                self.assertLessEqual(stats["changed_slots"], 4)
                self.assertGreaterEqual(stats["mixed25_known_miss_slots"], 4)
                for histogram in manifest["answer_start_quartiles"][family].values():
                    self.assertEqual(sum(histogram), 15)
            for arm in ARMS:
                self.assertEqual(totals[arm], sum(x[f"{arm}_known_miss_slots"]
                                                 for x in manifest["anchors_by_family"].values()))
