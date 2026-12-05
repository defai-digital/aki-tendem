import unittest
from types import SimpleNamespace

try:
    import torch
    from ranked_cuda import rerank_union
except ModuleNotFoundError as error:
    if error.name not in {"torch", "safetensors"}:
        raise
    missing = error.name
else:
    missing = None


@unittest.skipIf(missing, f"missing optional CUDA benchmark dependency: {missing}")
class TestUnion(unittest.TestCase):
    def test_duplicate_nominees_and_cross_slot_recovery(self):
        weight = torch.tensor([[4, 0], [9, 1], [3, 8], [20, 20]], dtype=torch.bfloat16)
        hidden = torch.eye(2, dtype=weight.dtype)
        # The second position supplies ID 1 for the first, which nominates it zero times.
        # ID 3 is deliberately outside the pool despite having the highest model scores.
        nominees = torch.tensor([[0, 2], [2, 1]])
        ids, vals = rerank_union(hidden, weight, nominees, 3)
        self.assertEqual(ids.tolist(), [[1, 0, 2], [2, 1, 0]])
        self.assertEqual(vals.tolist(), [[9, 4, 3], [8, 1, 0]])


@unittest.skipUnless(
    not missing
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (12, 0),
    "requires the SM120 CUDA serving environment",
)
class TestFP8Initialization(unittest.TestCase):
    def test_packed_table_matches_full_conversion_with_bounded_workspace(self):
        from fp8_ranked import FP8Ranked

        for rank, zero in ((512, False), (256, False), (512, True)):
            with self.subTest(rank=rank, zero=zero), torch.no_grad():
                # 8,193 rows exercise the last, single-row chunk. For the 256-wide
                # view, a larger value outside the selected columns must be ignored.
                table = torch.zeros((8193, 512), dtype=torch.bfloat16, device="cuda")
                if not zero:
                    table[:-1].uniform_(-1, 1)
                    table[-1, -1] = -16
                    if rank == 256:
                        table[0, 0] = 32
                ranked = SimpleNamespace(
                    coarse=table, basis=table[:2048], weight=table.new_empty(0)
                )
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                packed = FP8Ranked(ranked, rank)
                torch.cuda.synchronize()
                extra = torch.cuda.max_memory_allocated() - base
                # Allow the destination, basis copy, one 8 MiB chunk and allocator rounding.
                self.assertLess(extra, 16 * 2**20)
                raw = table[:, -rank:].float()
                scale = raw.abs().max().clamp_min(1e-8) / 448
                ref = (raw / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
                self.assertTrue(torch.equal(scale, packed.scale_w))
                self.assertEqual(packed.table.stride(), (1, rank))
                self.assertTrue(
                    torch.equal(ref.view(torch.uint8), packed.table.T.view(torch.uint8))
                )
                del packed


if __name__ == "__main__":
    unittest.main()
