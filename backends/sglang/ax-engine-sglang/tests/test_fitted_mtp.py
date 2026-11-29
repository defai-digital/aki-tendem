import importlib.util
from pathlib import Path
import unittest

try:
    import torch
    from safetensors import safe_open
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, "requires PyTorch and safetensors")
class FittedMtpTests(unittest.TestCase):
    def test_incremental_gqa_matches_full_causal_reference_and_can_discard_a_branch(self):
        from ax_engine_sglang.fitted_mtp import FittedMtpStep

        script = Path(__file__).resolve().parents[2] / "benchmarks/sglang/probe_compact_mtp_readout.py"
        spec = importlib.util.spec_from_file_location("fitted_mtp_oracle", script)
        oracle = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(oracle)
        rng = torch.Generator().manual_seed(83)

        def rand(*shape):
            return torch.randn(*shape, generator=rng) * 0.16

        cfg = dict(rms_norm_eps=1e-6, head_dim=8, num_attention_heads=4, num_key_value_heads=2,
                   rope_parameters={"partial_rotary_factor": 0.5, "rope_theta": 10000})
        h = 16
        weights = {name + ".weight": rand(h) for name in
                   ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm", "layers.0.input_layernorm",
                    "layers.0.post_attention_layernorm"]}
        weights["fc.weight"] = rand(h, 2*h)
        for name, shape in {"q_proj": (64,h), "k_proj": (16,h), "v_proj": (16,h),
                            "o_proj": (h,32), "q_norm": (8,), "k_norm": (8,)}.items():
            weights["layers.0.self_attn." + name + ".weight"] = rand(*shape)
        for name, shape in {"up_proj": (24,h), "gate_proj": (24,h), "down_proj": (h,24)}.items():
            weights["layers.0.mlp." + name + ".weight"] = rand(*shape)
        states = rand(2, 9, h)
        embed = rand(43, h)
        anchor_ids = torch.tensor([[1,7,5,16,29,4,3,36,8,10], [3,5,29,16,1,7,8,9,10,4]])
        # Position i consumes the target predecessor state and the anchor at i.
        refs = torch.stack([oracle.mtp_states(
            {"tokens": ids.tolist(), "row": 0}, lane.numpy(), embed, weights, cfg
        )[0] for lane, ids in zip(states, anchor_ids, strict=True)])
        block = FittedMtpStep(weights, cfg)
        compact_ids = torch.tensor([2, 7, 20, 23, 36])
        compact = rand(len(compact_ids), h)

        def scores(x):
            return compact_ids[(x @ compact.T).argmax(-1)]

        past = None
        for position in range(states.size(1)):
            hidden = states[:, position]
            anchor = embed[anchor_ids[:, position]]
            if position == 5:
                original = tuple(buf.clone() for buf in past)
                other, rejected = block(hidden, embed[[11,13]], past)
                self.assertEqual(rejected[0].shape[2], position + 1)
                self.assertFalse(torch.allclose(other, refs[:, position]))
                for actual, expected in zip(past, original, strict=True):
                    self.assertTrue(torch.equal(actual, expected))
            out, past = block(hidden, anchor, past)
            torch.testing.assert_close(out, refs[:, position], rtol=2e-5, atol=2e-6)
            self.assertTrue(torch.equal(scores(out), scores(refs[:, position])))
        self.assertEqual(past[0].shape, (2, 2, 9, 8))
        with self.assertRaises(ValueError):
            block(states[:1, 0], embed[anchor_ids[:1, 0]], past)


if __name__ == "__main__":
    unittest.main()
