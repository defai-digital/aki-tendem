import json
from pathlib import Path
import tempfile
import unittest

from tendem_native_design import screen_winner, stage


class NativeDesignTest(unittest.TestCase):
    def test_selects_highest_ratio_among_qualified_candidates(self):
        self.assertEqual(screen_winner({"wide": {"ratio": 1.15, "interval": [0.99, 1.2]},
                                        "short": {"ratio": 1.05, "interval": [1.01, 1.1]}}), "short")
        self.assertIsNone(screen_winner({"wide": {"ratio": 1.01, "interval": [1.005, 1.02]}}))

    def test_widening_only_changes_the_selector_in_the_serving_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "native"
            checkpoint.mkdir()
            weights = checkpoint / "model.safetensors"
            weights.write_bytes(b"fixture")
            config = {"hidden_size": 32, "dflash_config": {"selector_top_k": 16, "selector_rank": 8}}
            source = root / "config.json"
            source.write_text(json.dumps(config))
            for width in (16, 32):
                out = root / f"k{width}"
                stage(checkpoint, root, out, width)
                served = json.loads((out / "config.json").read_text())
                self.assertEqual(served["dflash_config"]["selector_top_k"], width)
                served["dflash_config"]["selector_top_k"] = 16
                self.assertEqual(served, config)
                self.assertTrue((out / weights.name).samefile(weights))
            self.assertEqual(json.loads(source.read_text()), config)


if __name__ == "__main__":
    unittest.main()
