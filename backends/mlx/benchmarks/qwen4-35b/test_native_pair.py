import unittest

from native_pair import (
    INDEX,
    MODES,
    PARENT,
    TILE_MODES,
    select_mode,
    summarize_probes,
    validate_reference,
    validate_selection,
)


def row(target, observed=None):
    return {
        "target": target,
        "observed": target if observed is None else observed,
        "max_abs_logits": 0.0 if observed is None else 1.0,
    }


def probe():
    return {
        "offset": 0,
        "inputs": [3, 4],
        "row0": row(4),
        "row1": row(5),
        "resumed": row(6),
        "rejected_resume": row(5),
        "serial_ns": 200,
        "pair_ns": 150,
    }


class NativePairTests(unittest.TestCase):
    def test_status_checks_bonus_and_rollback(self):
        p = probe()
        p["rejected_resume"] = row(5, 6)
        a = summarize_probes([[p]], tiles=True)
        self.assertEqual(a["row0"]["matching_ids"], 1)
        self.assertEqual(a["rejected_resume"]["matching_ids"], 0)
        b = summarize_probes([[probe()]], tiles=True)
        self.assertEqual(
            select_mode({TILE_MODES[0]: a, TILE_MODES[1]: b}), (TILE_MODES[1], True)
        )
        with self.assertRaises(ValueError):
            summarize_probes([[dict(p, rejected_resume=None)]], tiles=True)

    def test_speed_cannot_override_a_token_mismatch(self):
        p = probe()
        p.update(pair_ns=3, resumed=row(6, 9))
        m = {k: summarize_probes([[p]]) for k in MODES}
        self.assertEqual(select_mode(m), ("eager-exact", False))
        m["exact"] = summarize_probes([[probe()]])
        self.assertEqual(select_mode(m), ("exact", True))
        self.assertAlmostEqual(m["exact"]["pair_over_serial"], 0.75)

    def test_serving_requires_a_mode_that_passed_calibration(self):
        p = dict(probe(), row0=row(4, 9))
        metrics = {mode: summarize_probes([[p]]) for mode in MODES}
        rec = {
            "metrics": metrics,
            "selected": "eager-exact",
            "matched_ids_passed": False,
            "pair_engine": "binary",
            "target_index": INDEX,
            "parent": PARENT,
        }
        with self.assertRaisesRegex(ValueError, "no verifier matched"):
            validate_selection(rec, "binary")
        metrics["exact"] = summarize_probes([[probe()]])
        rec.update(selected="exact", matched_ids_passed=True)
        validate_selection(rec, "binary")

    def test_canonical_pairs_include_the_final_eos_decision(self):
        response = {"token_ids": [3, 4], "mtp": None}
        p = dict(probe(), row1=row(248044), resumed=None)
        validate_reference([[p]], [response], [10])
        with self.assertRaises(ValueError):
            validate_reference([[]], [response], [10])
        with self.assertRaises(ValueError):
            validate_reference([[dict(p, inputs=[3, 5])]], [response], [10])
        with self.assertRaises(ValueError):
            validate_reference([[dict(p, resumed=row(7))]], [response], [10])

    def test_token_cap_and_exact_label_alignment(self):
        p = probe()
        validate_reference([[p]], [{"mtp": None, "token_ids": [3, 4, 5, 6]}], [4])
        with self.assertRaises(ValueError):
            validate_reference(
                [[dict(p, row1=row(4))]],
                [{"mtp": None, "token_ids": [3, 4, 5, 6]}],
                [4],
            )
