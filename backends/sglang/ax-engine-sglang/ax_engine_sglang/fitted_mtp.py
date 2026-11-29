"""Incremental PyTorch reference for the AX fitted Qwen MTP draft block."""

import torch
import torch.nn.functional as F


class FittedMtpStep:
    """Advance equal-length requests by one anchor, returning a disposable KV branch."""

    def __init__(self, weights, config):
        self.weights = weights
        self.eps = config["rms_norm_eps"]
        self.head_dim = config["head_dim"]
        self.query_heads = config["num_attention_heads"]
        self.kv_heads = config["num_key_value_heads"]
        rope = config["rope_parameters"]
        dims = int(self.head_dim * rope["partial_rotary_factor"])
        if not 0 < dims <= self.head_dim or dims % 2 or self.query_heads % self.kv_heads:
            raise ValueError("unsupported fitted MTP attention dimensions")
        self.rotary_dims = dims
        self.freq = rope["rope_theta"] ** (
            -torch.arange(0, dims, 2, device=weights["fc.weight"].device).float() / dims
        )

    def _norm(self, x, name):
        scale = (1 + self.weights[name + ".weight"].float()).to(x.dtype)
        return F.rms_norm(x, (x.shape[-1],), scale, self.eps)

    def _linear(self, x, name):
        return F.linear(x, self.weights[name + ".weight"])

    def _rotary(self, x, cos, sin):
        left, right = x[..., :self.rotary_dims].float().chunk(2, dim=-1)
        rotated = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
        return torch.cat((rotated.to(x.dtype), x[..., self.rotary_dims:]), dim=-1)

    @torch.inference_mode()
    def __call__(self, predecessor, anchor_embedding, past=None):
        if predecessor.ndim != 2 or anchor_embedding.shape != predecessor.shape:
            raise ValueError("expected one predecessor and one anchor embedding per lane")
        batch = predecessor.size(0)
        position = 0
        if past is not None:
            k_past, v_past = past
            if (k_past.ndim != 4 or k_past.shape != v_past.shape
                    or k_past.shape[:2] != (batch, self.kv_heads)
                    or k_past.shape[-1] != self.head_dim):
                raise ValueError("incompatible fitted MTP KV branch")
            position = k_past.size(2)
        x = self._linear(torch.cat((self._norm(anchor_embedding, "pre_fc_norm_embedding"),
                                    self._norm(predecessor, "pre_fc_norm_hidden")), dim=-1), "fc")
        layer = "layers.0."
        attn = layer + "self_attn."
        z = self._norm(x, layer + "input_layernorm")
        q, gate = self._linear(z, attn + "q_proj").reshape(batch, self.query_heads, -1).chunk(2, dim=-1)
        k = self._linear(z, attn + "k_proj").reshape(batch, self.kv_heads, self.head_dim)
        v = self._linear(z, attn + "v_proj").reshape(batch, self.kv_heads, 1, self.head_dim)
        angle = self.freq * position
        cos, sin = angle.cos(), angle.sin()
        q = self._rotary(self._norm(q, attn + "q_norm"), cos, sin).unsqueeze(2)
        k = self._rotary(self._norm(k, attn + "k_norm"), cos, sin).unsqueeze(2)
        if past is not None:
            k = torch.cat((k_past, k), dim=2)
            v = torch.cat((v_past, v), dim=2)
        # Each key already lies at or before this query. An upper-left causal
        # mask on a one-row query would incorrectly hide all but the first key.
        attention = F.scaled_dot_product_attention(q, k, v, enable_gqa=True).flatten(1)
        x = x + self._linear(attention * gate.flatten(1).sigmoid(), attn + "o_proj")
        z = self._norm(x, layer + "post_attention_layernorm")
        mlp = layer + "mlp."
        x = x + self._linear(F.silu(self._linear(z, mlp + "gate_proj"))
                             * self._linear(z, mlp + "up_proj"), mlp + "down_proj")
        return self._norm(x, "norm"), (k, v)
