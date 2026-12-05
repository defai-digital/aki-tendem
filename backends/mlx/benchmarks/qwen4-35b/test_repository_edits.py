import ast
import json
import unittest
from pathlib import Path

from copy_context_replay import longer_context
from feature_prefix_copy import copy_candidate
from native_task_crossover import measure_tasks
from repository_edits import reference_ast


class RepositoryEditTests(unittest.TestCase):
    def test_reference_and_before_are_distinct_on_every_task(self):
        path = Path(__file__).with_name("repository-edits.json")
        for case in json.loads(path.read_text()):
            expected = case["expected"]
            with self.subTest(id=case["id"]):
                self.assertTrue(
                    reference_ast(ast.unparse(ast.parse(expected)), expected)
                )
                for bad in (
                    case["before"],
                    "pass",
                    expected + "\npass",
                    "def broken(",
                    "```python\n" + expected + "\n```",
                ):
                    self.assertFalse(reference_ast(bad, expected))

    def test_direct_reference_must_precede_other_routes(self):
        with self.assertRaisesRegex(ValueError, "direct reference"):
            measure_tasks(
                None,
                None,
                None,
                [],
                None,
                {"copy-only": [], "direct": []},
                "copy-only",
                "",
                None,
            )

    def test_conflicting_four_token_successors(self):
        history = [9, 1, 2, 3, 4, 10, 8, 1, 2, 3, 4, 11, 9, 1, 2, 3, 4]
        self.assertEqual(copy_candidate(history), (11, 6))
        self.assertEqual(longer_context(history), (10, 6))
        history[-5] = 7
        self.assertEqual(longer_context(history), (11, 6))

    def test_short_empty_and_overlapping_history(self):
        for history in ([], [2], [1, 2, 1], [1] * 33):
            self.assertEqual(longer_context(history), copy_candidate(history))
