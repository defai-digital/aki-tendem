import unittest

import torch
from state_nomination import fit, top_two


def fixture():
    book = torch.eye(4)
    runs = [
        {"decisions": [{"transition": [1, 0], "gold": 0}]},
        {
            "decisions": [
                {"transition": [-1, 0], "gold": 1},
                {"transition": [0, 1], "gold": 2},
                {"transition": [0, -1], "gold": 3},
            ]
        },
    ]
    return runs, book


class StateNominationTests(unittest.TestCase):
    def test_weights_shift_within_prompt_and_include_all_labels(self):
        runs, book = fixture()
        center, mean, fits, seen = fit(runs, book)
        self.assertEqual(seen, {0, 1, 2, 3})
        torch.testing.assert_close(mean, torch.tensor([1 / 2, 1 / 6, 1 / 6, 1 / 6]))
        torch.testing.assert_close(center, torch.tensor([1 / 3, 0.0]))
        # Physically repeating the short prompt's row gives an equal-row
        # least-squares reference with the same equal-prompt objective.
        x = torch.tensor(
            [[1.0, 0.0]] * 3 + [[-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
            dtype=torch.float64,
        )
        x -= x.mean(0)
        for arm, targets in (
            ("matched", [0, 0, 0, 1, 2, 3]),
            ("shifted", [0, 0, 0, 3, 1, 2]),
        ):
            y = book[targets].double()
            coef = torch.linalg.solve(
                x.T @ x + torch.eye(2) * 6 / 256, x.T @ (y - y.mean(0))
            )
            torch.testing.assert_close(fits[arm], coef.float())

    def test_fit_uses_a_shared_readout_and_can_nominate_unseen_ids(self):
        # Two training examples share a state but have different gold IDs.
        # The fitted response between their vectors points to a third token.
        book = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        book = torch.nn.functional.normalize(book)
        run = {
            "decisions": [{"transition": [1, 0], "ids": [0], "gold": t} for t in (0, 1)]
        }
        center, mean, fits, seen = fit([run], book)
        self.assertEqual(seen, {0, 1})
        query = (torch.tensor([[1.0, 0.0]]) - center) @ fits["matched"] + mean
        self.assertEqual(top_two(query, book)[0], [2, 0])

    def test_ties_prefer_lower_id_and_do_not_repeat_candidates(self):
        q = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        book = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        self.assertEqual(top_two(q, book), [[1, 2], [0, 1]])
