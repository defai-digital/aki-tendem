"""Checks of clean_corpus.py: which prompts and rows it keeps. No model, no network.

    python -m unittest -v test_clean_corpus        (from this folder)
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import clean_corpus as tool

HERE = Path(__file__).resolve().parent


def row(name, key, *turns, status=None):
    conversations = []
    for user in turns:
        conversations += [{"role": "user", "content": user}, {"role": "assistant", "content": f"answer to {user}"}]
    out = {"id": f"{name}:{key}", "conversations": conversations}
    return {**out, "status": status} if status else out


class CleanCorpus(unittest.TestCase):
    def test_avoid_drops_exact_and_half_shared_runs_only(self):
        avoid = tool.Avoid(["Write a function that returns the sum of two numbers given as strings"])
        self.assertTrue(avoid.hits("write a function   that returns the SUM of two numbers given as strings"))
        self.assertTrue(avoid.hits("Write a function that returns the sum of two numbers given as strings, in Rust"))
        self.assertFalse(avoid.hits("Write a function that reverses a linked list in place and returns its head"))
        self.assertFalse(avoid.hits("hello"))

    def test_cut_turns_keeps_whole_exchanges(self):
        conversation = row("ultrachat", "a", "one", "two", "three")["conversations"]
        self.assertEqual([m["content"] for m in tool.cut_turns(conversation, 2)],
                         ["one", "answer to one", "two", "answer to two"])

    def test_prompts_skip_answered_repeated_and_avoided(self):
        candidates = [row("gsm8k", str(i), f"question number {i} about apples and pears today") for i in range(6)]
        candidates += [candidates[0], row("magicoder-evol-instruct", "x", "other source")]
        avoid = tool.Avoid(["question number 3 about apples and pears today"])
        kept, dropped = tool.select_prompts(candidates, {"gsm8k": 4}, {"gsm8k:1"}, avoid, seed=0)
        self.assertEqual(sorted(r["id"] for r in kept), ["gsm8k:0", "gsm8k:2", "gsm8k:4", "gsm8k:5"])
        self.assertEqual(dropped, {"gsm8k": 1})
        with self.assertRaises(SystemExit):
            tool.select_prompts(candidates, {"gsm8k": 5}, {"gsm8k:1"}, avoid, seed=0)

    def test_rows_take_earlier_files_first_and_only_successes(self):
        first = [row("gsm8k", "a", "q", status="success"), row("gsm8k", "b", "q", status="error")]
        second = [row("gsm8k", "a", "again", status="success"), row("gsm8k", "c", "q", status="success"),
                  row("gsm8k", "d", "q", status="success"), row("codealpaca-20k", "z", "q", status="success")]
        kept = tool.select_rows([first, second], {"gsm8k": 2}, seed=0)
        self.assertEqual(sorted(r["id"] for r in kept), ["gsm8k:a", "gsm8k:c"])
        self.assertEqual(next(r for r in kept if r["id"] == "gsm8k:a")["conversations"][0]["content"], "q")
        with self.assertRaises(SystemExit):
            tool.select_rows([first, second], {"gsm8k": 4}, seed=0)
        self.assertEqual(len(tool.select_rows([first, second], {"gsm8k": 4}, seed=0, allow_short=True)), 3)

    def test_a_source_outside_the_registry_is_refused(self):
        with self.assertRaises(SystemExit):
            tool.quotas(["magicoder-evol-instruct=10"])

    def test_commands_write_rows_and_a_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "pool.jsonl").write_text("".join(json.dumps(row("ultrachat", str(i), f"a{i}", f"b{i}", f"c{i}")) + "\n"
                                                       for i in range(5)))
            (folder / "export.jsonl").write_text("".join(json.dumps({"instruction": f"write function {i}"}) + "\n"
                                                         for i in range(5)))
            run = lambda *args: subprocess.run([sys.executable, str(HERE / "clean_corpus.py"), *args], check=True,  # noqa: E731
                                               capture_output=True)
            run("prompts", "--pool", str(folder / "pool.jsonl"), "--export",
                f"self-oss-instruct-sc2={folder / 'export.jsonl'}:instruction", "--chat-turns", "2",
                "--take", "ultrachat=3", "self-oss-instruct-sc2=2", "--out", str(folder / "input.jsonl"))
            rows = [json.loads(line) for line in (folder / "input.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(sum(m["role"] == "user" for m in r["conversations"]) <= 2 for r in rows))
            manifest = json.loads((folder / "input.jsonl.manifest.json").read_text())
            self.assertEqual(manifest["sources"]["self-oss-instruct-sc2"]["licence"], "ODC-BY 1.0")
            self.assertEqual(manifest["out"]["rows"], 5)
            run("assemble", "--rows", str(folder / "input.jsonl"), "--take", "ultrachat=2", "--out", str(folder / "c.jsonl"))
            self.assertEqual(len((folder / "c.jsonl").read_text().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
