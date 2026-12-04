import unittest

from native_data_pairs import fields, pair, replay_revision


def row(i, prompt):
    return {"id": f"ultrachat:{i}", "conversations": [
        {"role": "user", "content": prompt}, {"role": "assistant", "content": "answer"}]}


class NativeDataPairsTest(unittest.TestCase):
    def test_replay_uses_original_row_ids_and_rejects_shuffled_index(self):
        old = [row(i, f"old prompt {i}") for i in range(3)]
        new = [row(i+3, f"new prompt {i}") for i in range(3)]
        matches = list(zip(old[:2], new[:2]))
        revision = {"row_index": 1, "seen_original": old[1]["id"], "removed": new[1]["id"],
                    "seen_replacement": old[2]["id"], "added": new[2]["id"]}
        with self.assertRaisesRegex(ValueError, "selected pair"):
            replay_revision(matches, old, new, {**revision, "row_index": 0})
        replay_revision(matches, old, new, revision)
        self.assertEqual(matches, [(old[0], new[0]), (old[2], new[2])])

    def test_matched_and_disjoint(self):
        old = [row(1, "one old prompt"), row(2, "two old prompts")]
        pool = [row(3, " ONE   old prompt "), row(1, "changed text"), row(4, "a fresh prompt"),
                row(5, "b fresh prompt"), row(6, "a fresh prompt")]
        result = pair(old, pool, {"ultrachat": 2}, 42)
        self.assertEqual({b["id"] for a, b in result} & {"ultrachat:1", "ultrachat:3"}, set())
        self.assertEqual(len({fields(b)[1] for a, b in result}), 2)
        self.assertTrue(all(fields(a)[0] == fields(b)[0] for a, b in result))
        self.assertEqual(result, pair(old, pool, {"ultrachat": 2}, 42))
        with self.assertRaises(ValueError):
            pair(old, pool, {"ultrachat": 3}, 42)


if __name__ == "__main__":
    unittest.main()
