import unittest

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


if __name__ == "__main__":
    unittest.main()
