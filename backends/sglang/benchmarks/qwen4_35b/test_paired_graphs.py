import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from paired.measure import ARMS, measure_graphs
from stable import repeat_heads


class PairedGraphTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.control = Path(tmp.name) / "selector"
        self.control.write_bytes(bytes([0, 255]))
        self.log = Path(tmp.name) / "log"
        self.log.write_text(
            "".join(
                f"TENDEM_CAPTURED {arm} graph\nTENDEM_REPLAY {i}\n"
                for i, arm in enumerate(ARMS)
            )
        )
        self.cases = [{"id": i} for i in range(3)]

    def generate(self, base, case, cap, *, ignore_eos):
        lane = self.control.read_bytes()[0]
        with self.control.open("r+b") as f:
            f.seek(1)
            f.write(bytes([lane]))
        return dict(case, token_ids=[0] * (cap if ignore_eos else 2), replay=lane)

    def test_counterbalance_and_selection(self):
        for fixed in (True, False):
            null = None if fixed else self.log.with_name("null.json")
            rows = measure_graphs(
                None,
                self.cases,
                self.generate,
                self.control,
                self.log,
                null_output=null,
            )
            for row in rows:
                self.assertEqual(row["arm"], ARMS[row["replay"]])
                self.assertEqual(len(row["token_ids"]), 64 if fixed else 2)
            per_case = [r for r in rows if r["id"] == 0]
            positions = Counter((r["arm"], r["slot"]) for r in per_case)
            arms = ARMS if fixed else ARMS[:3]
            self.assertEqual(
                positions,
                {(a, j): 1 if fixed else 2 for a in arms for j in range(len(arms))},
            )
            if null:
                self.assertEqual(len(json.loads(null.read_text())), 2 * len(self.cases))

    def test_fp8_study_rejects_a_stale_compact_capture(self):
        cases = [dict(c, panel="holdout") for c in self.cases]
        with patch.object(repeat_heads.panel, "generate", self.generate):
            with self.assertRaisesRegex(ValueError, "missing draft head capture"):
                repeat_heads.measure(None, cases, self.control, self.log, rep=0)
            self.log.write_text(self.log.read_text().replace("compact", "fp8_r512"))
            rows = repeat_heads.measure(None, cases, self.control, self.log, rep=0)
        self.assertEqual(len(rows), len(cases) * 2 * len(repeat_heads.HEADS))
        for row in rows:
            self.assertEqual(row["arm"], repeat_heads.HEADS[row["replay"]])

    def test_stale_replay_fails_before_recording(self):
        with self.assertRaisesRegex(ValueError, "missing draft graph replay"):
            measure_graphs(
                None, self.cases, lambda *a, **kw: {}, self.control, self.log
            )


if __name__ == "__main__":
    unittest.main()
