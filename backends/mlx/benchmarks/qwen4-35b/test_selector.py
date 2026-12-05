import json
import unittest

from calibrate import PARENT, fit, loss
from compare import first_slot_error
from panel import decisions, shadow_top32
from ranking_diagnostics import summarize


def slots():
    return [
        "TENDEM_SLOT "
        + json.dumps(
            {
                "slot": i,
                "ids": list(range(16)),
                "unary": [2] + [0] * 15,
                "edge": [0] * 16,
            }
        )
        for i in range(7)
    ]


class SelectorTest(unittest.TestCase):
    def test_rejection_and_capped_final_round(self):
        trace = (
            slots()
            + ["TENDEM_VERIFY 0 0", "TENDEM_VERIFY 0 3"]
            + slots()
            + ["TENDEM_VERIFY 0 0"]
        )
        self.assertEqual([r["slot"] for r in decisions("\n".join(trace))], [0, 1, 0])

    def test_rejects_after_first_miss(self):
        with self.assertRaisesRegex(ValueError, "invalid verification"):
            decisions("\n".join(slots() + ["TENDEM_VERIFY 0 1", "TENDEM_VERIFY 0 0"]))

    def test_replayed_proposal(self):
        with self.assertRaisesRegex(ValueError, "replay"):
            decisions("\n".join(slots() + ["TENDEM_VERIFY 9 9"]))

    def test_candidate_only_changes_edge(self):
        row = {"slot": 0, "ids": [0, 1], "unary": [3, 4], "edge": [2, 4], "gold": 1}
        parent = {"decisions": [row]}
        candidate = {"decisions": [dict(row, edge=[1, 2])]}
        self.assertEqual(first_slot_error(parent, candidate, 0.5)["edge_l2_error"], 0)
        with self.assertRaisesRegex(ValueError, "unary"):
            first_slot_error(parent, {"decisions": [dict(row, unary=[0, 1])]}, 0.5)

    def test_codebook_indices_cannot_wrap_or_coerce(self):
        for token in (-1, 248320, 19.5, True):
            trace = slots()
            row = json.loads(trace[0].split(" ", 1)[1])
            row["ids"][1] = token
            trace[0] = "TENDEM_SLOT " + json.dumps(row)
            with (
                self.subTest(token=token),
                self.assertRaisesRegex(ValueError, "candidate set"),
            ):
                decisions("\n".join(trace + ["TENDEM_VERIFY 0 0"]))
        for gold in (-1, 248320):
            with (
                self.subTest(gold=gold),
                self.assertRaisesRegex(ValueError, "target token ID"),
            ):
                decisions("\n".join(slots() + [f"TENDEM_VERIFY 0 {gold}"]))

    def test_shadow_ranks_reject_invalid_tail_ids(self):
        ids = list(range(16))
        for invalid in (True, 16.0, -1, 248320):
            top = list(range(32))
            top[16] = invalid
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "shadow rank"),
            ):
                shadow_top32({"ids": ids, "top32": top})

    def test_equal_scores(self):
        data = slots()
        row = json.loads(data[0].split(" ", 1)[1])
        row["unary"][1] = row["unary"][0]
        data[0] = "TENDEM_SLOT " + json.dumps(row)
        self.assertEqual(
            decisions("\n".join(data + ["TENDEM_VERIFY 0 1"]))[0]["gold"], 1
        )

    def test_token_groups_include_outside_targets_without_imputing_margins(self):
        class Tokenizer:
            def decode(self, ids, **kwargs):
                return " ," if ids == [0] else " word"

        trace = slots() + ["TENDEM_VERIFY 0 0", "TENDEM_VERIFY 0 20"]
        run = {
            "prompt": "fixed",
            "token_ids": [4, 0, 20],
            "dflash2": {"rounds": 1},
            "decisions": decisions("\n".join(trace)),
        }
        groups = summarize({"runs": [run]}, ["fixed"], Tokenizer())["by_target_token"]
        self.assertEqual(
            groups["ascii_punctuation_or_space"]["accepted_median_margin"], 2
        )
        self.assertEqual(groups["other"]["outside"], 1)
        self.assertIsNone(groups["other"]["rejected_median_margin"])

    def test_logits_and_split(self):
        row = {"unary": [0, 0], "edge": [0, 1], "ids": [7, 8], "gold": 8}
        self.assertLess(loss(row, 1.5), loss(row, 1))
        with self.assertRaisesRegex(ValueError, "calibration"):
            fit({"split": "holdout", "draft_sha256": PARENT})


if __name__ == "__main__":
    unittest.main()
