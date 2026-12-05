import itertools
import unittest

from compact_pair import EOS
from compact_rank_budget import oracle_rounds


class BudgetTests(unittest.TestCase):
    def test_greedy_two_step_oracle_attains_minimum_rounds(self):
        # Enumerate every binary match pattern on each short request and all
        # legal choices to skip or exploit an eligible two-token transition.
        stop = next(iter(EOS))
        for size in range(1, 7):
            for hits in itertools.product((False, True), repeat=size):
                for cap in (size + 1, size + 3):
                    anchors = [
                        (
                            1,
                            stop if cap > size + 1 and i == size - 1 else 2,
                            3,
                            2 if hit else 3,
                            1,
                        )
                        for i, hit in enumerate(hits)
                    ]
                    cost = [0] * (size + 2)
                    for i in reversed(range(size)):
                        cost[i] = 1 + cost[i + 1]
                        if hits[i] and cap - i > 2 and anchors[i][1] != stop:
                            cost[i] = min(cost[i], 1 + cost[i + 2])
                    self.assertEqual(oracle_rounds(anchors, cap, 2), cost[0])
