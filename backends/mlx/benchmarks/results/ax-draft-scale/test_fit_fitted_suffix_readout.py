import unittest

from fit_fitted_suffix_readout import fit


class SuffixReadoutTest(unittest.TestCase):
    def test_keeps_reached_suffix_hits_and_both_stops_with_the_parent_bias(self):
        parent = dict(schema="test", tokens=[9, 13, 20, 44, 55, 248044, 248046],
                      bias=[0, 0.1, 2, 0.5, 0, -2, 0])
        window = dict(learned=[9, 44, 20, 55], accepted=2, published=[9, 44, 13],
                      scores=[1., 2.] * 4, remaining=8, offset=0, terminal=[248044, 248046])
        sample = dict(id="example", tokens=[9, 44, 13], finish_reason="length", step_count=1,
                      checkpoint_replayed_inputs=0, draft_position_trace=[window],
                      performance={"mtp": dict(draft_tokens=4, accepted_tokens=2, decode_steps=1)})
        head = fit(parent, [sample], [sample], [dict(tokens=[20]*20)], 3)
        self.assertEqual(head["tokens"], [44, 248044, 248046])
        self.assertEqual(head["bias"], [0.5, -2, 0])
        self.assertEqual(fit(parent, [sample], [sample], [], 7), parent)
        with self.assertRaises(ValueError):
            fit(parent, [sample], [{**sample, "tokens": [55]}], [], 4)


if __name__ == "__main__":
    unittest.main()
