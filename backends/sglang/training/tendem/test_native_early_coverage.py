"""Check delivered-token alignment and the matched SpecForge training rows without a GPU."""
import base64
from copy import deepcopy
import io
import json
from pathlib import Path
import random
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import native_early_coverage as experiment


def trace(rid, answer):
    rounds = []
    offset = 0
    # One absent and one present rejection at each depth 1–3, then a depth-4 miss.
    for accepted, present in [(0, False), (0, True), (1, False), (1, True),
                              (2, False), (2, True), (3, False)]:
        cand = [-1] * (15 * 16)
        # Put the true token in the last candidate column to catch top-1 membership mistakes.
        truth = answer[offset + accepted + 1]
        cand[(accepted if present else accepted + 1) * 16 + 15] = truth
        rows = answer[offset:offset + accepted + 1]
        rounds.append(dict(rid=rid, round=len(rounds), bs=1, kind="tree", width=32, top_k=16,
                           positions=15, accept=accepted, anchor=rows[0], tokens=rows,
                           cand=base64.b64encode(struct.pack("<240i", *cand)).decode()))
        offset += len(rows)
    while offset < len(answer):
        rows = answer[offset:offset + 16]
        # Eager rounds have no lattice but still advance the verified stream.
        rounds.append(dict(rid=rid, round=len(rounds), bs=1, kind="tree", width=32,
                           accept=len(rows)-1, anchor=rows[0], tokens=rows))
        offset += len(rows)
    return rounds


class EarlyCoverageTest(unittest.TestCase):
    def setUp(self):
        self.answer = list(range(40))
        self.rows = trace("test", self.answer)

    def marks(self, rows, answer=None):
        return experiment.paired_marks(rows, self.answer if answer is None else answer,
                                       "test", random.Random(42))

    def test_original_block_start_and_same_rejection_depth(self):
        marks, counts = self.marks(self.rows)
        self.assertEqual(counts, {1: 1, 2: 1, 3: 1})
        self.assertEqual(marks, {"absent": [0, 2, 6], "present": [1, 4, 9]})

    def test_truncated_horizon_and_unmatched_depth(self):
        # Last delivered index is 20. Starts 6 and 9 have fewer than 15 verified successors.
        marks, counts = self.marks(self.rows, self.answer[:21])
        self.assertEqual(counts, {1: 1, 2: 1})
        self.assertEqual(marks["absent"], [0, 2])
        rows = deepcopy(self.rows)
        del rows[5]["cand"]
        marks, counts = self.marks(rows)
        self.assertEqual(counts[3], 0)
        self.assertEqual(len(marks["present"]), 2)

    def test_corrupt_or_mixed_request_fails(self):
        for key, value in (("rid", "other"), ("bs", 2), ("round", 0), ("anchor", -5),
                           ("cand", "AAAA"), ("tokens", [888]), ("width", 16)):
            with self.subTest(key=key):
                rows = deepcopy(self.rows)
                rows[1][key] = value
                with self.assertRaises(ValueError):
                    self.marks(rows)
        with self.assertRaisesRegex(ValueError, "does not cover"):
            self.marks(self.rows[:-1])

    def test_generate_uses_request_id_natural_stop_and_remaining_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = Path(tmp) / "trace.jsonl"
            live.write_text("old request")
            def respond(request, timeout):
                body = json.loads(request.data)
                self.assertEqual(body["rid"], "test")
                self.assertEqual(body["sampling_params"], {"temperature": 0, "max_new_tokens": 48})
                self.assertFalse(live.exists())
                records = [dict(self.rows[0], rid="previous"), *self.rows]
                live.write_text("".join(json.dumps(r) + "\n" for r in records))
                reply = {"output_ids": self.answer, "meta_info": {"finish_reason": {"type": "stop"}}}
                return io.BytesIO(json.dumps(reply).encode())
            with patch("urllib.request.urlopen", side_effect=respond):
                answer, rows = experiment.capture("http://127.0.0.1:30640", live, [9] * 2000, "test")
            self.assertEqual(answer, self.answer)
            self.assertEqual(self.marks(rows), self.marks(self.rows))

    def test_capture_to_paired_corpora(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = SimpleNamespace(release=root/"release", diagnostic=root/"panel", pool=root/"pool",
                                   exclude_training=[root/"parent"], avoid=[], seed=42, per_family=1)
            args.release.write_text("[[1]]")
            args.diagnostic.write_text("[[2]]")
            class Tokenizer:
                def decode(self, ids):
                    return "<|im_start|>user\n" + {1: "private release", 2: "diagnostic prompt"}[ids[0]] + "<|im_end|>"
                def apply_chat_template(self, messages, **kwargs):
                    return [99] + list(messages[0]["content"].encode())
            def row(name, text):
                return {"id": name, "conversations": [{"role": "user", "content": text}]}
            def write(path, rows):
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            write(args.pool, [row("ultrachat:1", "PRIVATE release"), row("ultrachat:2", "diagnostic prompt"),
                              row("ultrachat:3", "used training"), row("ultrachat:4", "new chat"),
                              row("self-oss-instruct-sc2:2", "new code")])
            write(root/"parent", [row("ultrachat:5", "used   training")])
            called = []
            def generate(ids, rid):
                called.append(bytes(ids[1:]).decode())
                return self.answer, trace(rid, self.answer)
            with patch.object(experiment, "RELEASE_IDS", experiment.digest([[1]])), \
                    patch.object(experiment, "DIAGNOSTIC_IDS", experiment.digest([[2]])):
                info = experiment.build(args, Tokenizer(), generate, root)
                self.assertCountEqual(called, ["new chat", "new code"])
                with self.assertRaisesRegex(ValueError, "wrong frozen"):
                    experiment.held_texts(Tokenizer(), args.diagnostic, args.release)
            self.assertEqual(info["counts"], {"chat": 1, "code": 1})
            outputs = [experiment.read(root/f"{a}.jsonl") for a in experiment.ARMS]
            for a, b in zip(*outputs, strict=True):
                self.assertEqual(a["id"], b["id"])
                self.assertEqual(a["input_ids"], b["input_ids"])
                start = len(a["input_ids"]) - len(self.answer)
                for record, expected in ((a, [0, 2, 6]), (b, [1, 4, 9])):
                    mask = record["loss_mask"]
                    self.assertEqual(mask[:start], [0] * start)
                    self.assertEqual([i for i, m in enumerate(mask[start:]) if m == 2], expected)
                    self.assertEqual(set(mask[start:]), {1, 2})
