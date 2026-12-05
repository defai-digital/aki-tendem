import tempfile
import unittest
from pathlib import Path

from compact_prepack import export
from compact_prepacked_study import DISK
from original512_affine4 import ORIGINAL, Q4, qualifies


class PrecisionTests(unittest.TestCase):
    def test_advance_requires_all_three_screen_conditions(self):
        small = {"pct": 0.01}
        wide = {"pct": -2}
        peaks = {DISK: [100, 101], Q4: [100, 99]}
        comparisons = {Q4 + "_vs_" + DISK: small, Q4 + "_vs_" + ORIGINAL: wide}
        report = {
            "panels": {"distinct": {"comparisons": comparisons}},
            "peak_footprint_bytes": peaks,
        }
        self.assertTrue(qualifies(report))
        for bad in (float("nan"), -2.01):
            wide["pct"] = bad
            self.assertFalse(qualifies(report))
        wide["pct"] = 0
        for bad in (0, float("inf")):
            small["pct"] = bad
            self.assertFalse(qualifies(report))
        small["pct"] = 1
        peaks[Q4][1] = 101
        self.assertFalse(qualifies(report))

    def test_unadmitted_precision_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            output = source / "packed"
            for bits, original in ((4, False), (2, True)):
                with self.assertRaises(ValueError):
                    export(source, output, original=original, bits=bits)
                self.assertFalse(output.exists())
