import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

from fit_projection import examples
from selector_conditioned import correction, train
from selector_gap import panel_items
from selector_scale import first_rejections, selected_prompts, training_arms


class ScaleTests(unittest.TestCase):
    def test_source_prefixes_restore_selected_order_and_check_prompt_digests(self):
        rows = [{"prompt": "  café  "}, {"prompt": "second"}]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name, text in (
                ("part.json", "[\n " + ",\n".join(map(json.dumps, rows)) + ', {"p": "'),
                ("part.jsonl", "\n".join(map(json.dumps, rows)) + '\n{"p": "'),
            ):
                raw = text.encode() + b"\xc3"
                (directory / name).write_bytes(raw)
                spec = {
                    "file": name,
                    "prefix_sha256": hashlib.sha256(raw).hexdigest(),
                    "field": "prompt",
                    "rows": [
                        {
                            "row": i,
                            "sha256": hashlib.sha256(
                                rows[i]["prompt"].strip().encode()
                            ).hexdigest(),
                        }
                        for i in (1, 0)
                    ],
                }
                self.assertEqual(selected_prompts(directory, spec), ["second", "café"])
                spec["rows"][0]["sha256"] = "wrong"
                with self.assertRaisesRegex(ValueError, "prompt digest"):
                    selected_prompts(directory, spec)
                spec["prefix_sha256"] = "wrong"
                with self.assertRaisesRegex(ValueError, "prefix digest"):
                    selected_prompts(directory, spec)

    def test_first_rejection_buckets_skip_accepted_tokens(self):
        audit = {"ids": list(range(16)), "top32": list(range(32)), "proposal": 0}
        run = {"decisions": [dict(audit, gold=t) for t in (0, 15, 16, 31, 32)]}
        result = first_rejections({"chat": ["a"]}, [run])
        self.assertEqual(result["chat"], {"top16": 1, "rank17_32": 2, "outside32": 1})
        run["decisions"][0]["ids"] = list(reversed(range(16)))
        with self.assertRaisesRegex(ValueError, "shadow rank"):
            first_rejections({"chat": ["a"]}, [run])

    def test_labels_follow_the_capture_order(self):
        domains = {"code": ["a", "b"], "chat": ["c", "d"]}
        self.assertEqual(
            list(panel_items(domains)),
            [("code", 0, "a"), ("chat", 0, "c"), ("code", 1, "b"), ("chat", 1, "d")],
        )
        with self.assertRaises(ValueError):
            list(panel_items({"code": ["a"], "chat": ["c", "d"]}))

    def test_mixed_comparison_has_nested_balanced_sources(self):
        original = [("old", i % 3, i) for i in range(96)]
        other = [("new", i % 3, i) for i in range(96)]
        arms = training_arms(original, other)
        self.assertEqual([len(arm) for arm in arms.values()], [96, 96, 96, 144, 192])
        self.assertLess(set(arms["mixed96"]), set(arms["mixed144"]))
        self.assertLess(set(arms["mixed144"]), set(arms["mixed192"]))
        for name in ("mixed96", "mixed192"):
            arm = arms[name]
            for source in ("old", "new"):
                for domain in range(3):
                    self.assertEqual(
                        sum(r[:2] == (source, domain) for r in arm), len(arm) // 6
                    )

    def test_duplicate_training_preserves_regularization(self):
        rng = torch.Generator().manual_seed(31)
        book = torch.randn(3, 4, generator=rng)
        runs = []
        for length in (3, 6, 7):
            rows = []
            for _ in range(length):
                state = torch.randn(4, generator=rng)
                edges = book @ state
                unary = torch.randn(3, generator=rng)
                rows.append(
                    {
                        "ids": [0, 1, 2],
                        "transition": state.tolist(),
                        "edge": edges.tolist(),
                        "unary": unary.tolist(),
                        "gold": int(torch.randint(3, (), generator=rng)),
                        "proposal": int((unary + edges).argmax()),
                    }
                )
            runs.append({"decisions": rows})
        coords = torch.randn(16, 2, generator=rng)
        data = examples(runs, book)
        doubled = examples(runs * 2, book)
        torch.testing.assert_close(doubled[3], data[3].repeat(2) / 2)
        predictions = []
        for batch, inputs in ((data, coords), (doubled, coords.repeat(2, 1))):
            params = train(batch, inputs)
            predictions.append(data[1] + correction(data[0], coords, *params)[0])
        self.assertTrue(
            torch.equal(predictions[0].argmax(-1), predictions[1].argmax(-1))
        )
