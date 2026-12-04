import unittest

try:
    import numpy as np
    from calibrate import PARENT
    from compare import first_slot_error
    from group_calibration import checked_runs, fit
    from group_eval import replay_switches, study
    missing = None
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    missing = error.name


@unittest.skipIf(missing, f"missing optional training dependency: {missing}")
class GroupCalibrationTest(unittest.TestCase):
    def test_fit_uses_successor_id_and_ignores_uncovered_gold(self):
        groups = np.array([True, False])
        rows = [
            {"ids": [1, 0], "unary": [0, 0], "edge": [2, 2], "gold": gold}
            for gold in (1, 9)
        ]
        result = fit([{"decisions": rows}], groups)
        self.assertEqual(result["covered_decisions"], 1)
        self.assertLess(result["symbol"], 1)
        self.assertGreater(result["other"], 1)

    def test_replay_counts_damage_and_recovery(self):
        row = {"ids": [1, 0], "unary": [0, 1], "edge": [2, 0], "proposal": 1}
        scales = np.array([1, 0.25], dtype=np.float32)
        run = {"decisions": [dict(row, gold=gold) for gold in (0, 1, 3)]}
        replay = replay_switches(run, scales)
        self.assertEqual((replay["recovered"], replay["lost"]), (1, 1))
        self.assertLess(
            replay["covered_mean_nll"]["candidate"],
            replay["covered_mean_nll"]["parent"],
        )
        with self.assertRaisesRegex(ValueError, "identity replay"):
            replay_switches({"decisions": [dict(row, gold=0, proposal=0)]}, scales)
        parent = {"decisions": [dict(row, gold=0, slot=0)]}
        candidate = {"decisions": [dict(row, gold=0, slot=0, edge=[0.5, 0])]}
        self.assertEqual(
            first_slot_error(parent, candidate, scales)["edge_l2_error"], 0
        )

    def test_fit_rejects_mixed_engines(self):
        panel = {
            "split": "chat",
            "draft_sha256": PARENT,
            "target_index_sha256": "t",
            "engine_sha256": "b",
            "runs": [{"prompt": "p"}],
        }
        with self.assertRaisesRegex(ValueError, "invalid parent traces"):
            checked_runs(panel, "chat", "t", "a", {"chat": ["p"]})

    def test_stratified_resampling_keeps_domains_paired(self):
        def case(rounds):
            return {
                "domain": "coding" if rounds == 9 else "chat",
                "parent": {"rounds": 10, "tokens": 40},
                "candidate": {"rounds": rounds, "tokens": 40},
                "replay": {"recovered": 1, "lost": 1, "covered_mean_nll": None},
                "parent_matches_direct": True,
                "candidate_matches_direct": True,
            }

        result = study([case(9), case(11)] * 12)
        self.assertEqual(result["round_change_pct_ci95"], [0, 0])
        self.assertEqual(result["fewer_equal_more_rounds"], [12, 0, 12])
        different = dict(case(11), candidate_matches_direct=False)
        result = study([case(9), different] * 12)
        self.assertIsNone(result["round_change_pct"])
        self.assertIsNone(result["round_change_pct_ci95"])
