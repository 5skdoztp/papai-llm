"""GQA в attention: enable_gqa эквивалентен repeat_interleave, без копий K/V."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from moe_llm.config import ModelConfig
from moe_llm.model import GatedAttention, apply_rope, doc_segments_from_ids


def old_attention(m, x, positions, doc_ctx, position_limit):
    B, T, _ = x.shape
    gate = 2 if m.cfg.use_attention_output_gate else 1
    qkv = m.q_proj(x)
    q = qkv[..., : m.q_dim].view(B, T, m.nh, m.hd).transpose(1, 2)
    gate_g = None
    if gate == 2:
        gate_g = qkv[..., m.q_dim:].view(B, T, m.nh, m.hd).transpose(1, 2)
    k = m.k_proj(x).view(B, T, m.nkv, m.hd).transpose(1, 2)
    v = m.v_proj(x).view(B, T, m.nkv, m.hd).transpose(1, 2)
    q = m.q_norm(q)
    k = m.k_norm(k)
    cos, sin = m.rope(positions, position_limit)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)
    if m.repeats > 1:
        k = k.repeat_interleave(m.repeats, dim=1)
        v = v.repeat_interleave(m.repeats, dim=1)
    if doc_ctx is None:
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           scale=m.attn_scale)
    else:
        rows = []
        for b, segs in enumerate(doc_ctx[1]):
            rows.append(torch.cat([
                F.scaled_dot_product_attention(
                    q[b:b + 1, :, s:e], k[b:b + 1, :, s:e],
                    v[b:b + 1, :, s:e], is_causal=True, scale=m.attn_scale)
                for s, e in segs
            ], dim=2))
        o = rows[0] if B == 1 else torch.cat(rows, dim=0)
    o = o.transpose(1, 2).reshape(B, T, m.q_dim)
    if gate_g is not None:
        o = o * torch.sigmoid(gate_g.transpose(1, 2).reshape(B, T, m.q_dim))
    return m.o_proj(o)


def main():
    cfg = ModelConfig(
        hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, use_attention_output_gate=True,
        max_position_embeddings=64,
    )
    cfg.validate()
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        torch.manual_seed(0)
        m = GatedAttention(cfg).to(dev).train()
        x = torch.randn(1, 16, cfg.hidden_size, device=dev,
                        requires_grad=True)
        positions = torch.arange(16, device=dev).unsqueeze(0)
        doc_ids = torch.zeros(1, 16, dtype=torch.long, device=dev)
        doc_ids[:, 8:] = 1
        doc_ctx = (doc_ids, doc_segments_from_ids(doc_ids))
        for ctx in (None, doc_ctx):
            o_ref = old_attention(m, x, positions, ctx, 16)
            g_ref = torch.autograd.grad(o_ref.square().mean(),
                                        [x, *m.parameters()])
            o_new = m(x, positions, ctx, 16)
            g_new = torch.autograd.grad(o_new.square().mean(),
                                        [x, *m.parameters()])
            assert torch.allclose(o_ref, o_new, atol=1e-6, rtol=1e-5), dev
            for a, b in zip(g_ref, g_new):
                assert torch.allclose(a, b, atol=1e-5, rtol=1e-4), dev
    print("OK: GQA enable_gqa == repeat_interleave (forward и градиенты)")


if __name__ == "__main__":
    main()
