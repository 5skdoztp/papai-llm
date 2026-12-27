"""Кэшированный инференс: эквивалентность полному форварду и generate.

Покрывает: пошаговый/чанковый декод с KV + DeltaNet + PLE-кэшем,
границы документов (EOS) и сброс состояния, скользящее окно max_context
в generate, отсутствие .item()-синхронизаций в eval-форварде MoE.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from moe_llm.config import ModelConfig
from moe_llm.inference import generate
from moe_llm.model import QwenMoE

EOS = 2


def tiny_config(**kw) -> ModelConfig:
    base = dict(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        num_linear_value_heads=2,
        linear_value_head_dim=32,
        linear_layers_ratio=2,   # full_attention_last=True: слои 1,3 — GQA; 0,2 — DeltaNet
        num_experts=4,
        num_experts_per_tok=2,
        router_top_k=2,
        num_shared_experts=1,
        moe_intermediate_size=32,
        shared_intermediate_size=64,
        num_mtp_layers=0,
        max_position_embeddings=128,
        use_engram=True,
        engram_orders=(2, 3),
        engram_heads_per_order=8,
        engram_head_bucket=32,
        engram_conv_kernel=4,
        engram_ple_layer=1,
        engram_eos_token_id=EOS,
    )
    base.update(kw)
    cfg = ModelConfig(**base)
    cfg.validate()
    return cfg


def make_ids(B=1, T=40, seed=0, eos_positions=()):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(4, 200, (B, T), generator=g)
    for b, positions in enumerate(eos_positions):
        for p in positions:
            ids[b, p] = EOS
    return ids


def run_cached(model, ids, chunks):
    """Прогоняет ids через единый кэш чанками (список длин) -> логиты."""
    cache = model.new_cache(capacity=ids.shape[1] + 8, batch_size=ids.shape[0])
    outs = []
    pos = 0
    for n in chunks:
        if pos >= ids.shape[1]:
            break
        end = min(ids.shape[1], pos + n)
        out = model(ids[:, pos:end], use_mtp=False, cache=cache)
        outs.append(out["logits"])
        pos = end
    if pos < ids.shape[1]:
        out = model(ids[:, pos:], use_mtp=False, cache=cache)
        outs.append(out["logits"])
    return torch.cat(outs, dim=1), cache


def test_cached_matches_full():
    torch.manual_seed(0)
    cfg = tiny_config()
    model = QwenMoE(cfg)
    model.eval()
    # короткий документ (</s></s> подряд) + границы на разной глубине
    ids = make_ids(1, 40, seed=1, eos_positions=[[12, 13, 30]])
    with torch.no_grad():
        full = model(ids, use_mtp=False)["logits"][0]

    # по одному токену (prefill длиной 1, затем decode)
    got_tok, cache = run_cached(model, ids, [1] * ids.shape[1])
    err_tok = (full - got_tok[0]).abs().max().item()
    assert err_tok < 1e-4, f"token-by-token кэш разошёлся: {err_tok}"
    assert torch.equal(full.argmax(-1), got_tok[0].argmax(-1))
    # в KV остаётся только текущий (последний) документ: токены 31..39 = 9
    assert cache.last_doc_id == [3], cache.last_doc_id
    kv_lens = [s["lengths"] for s in cache.kv if s is not None]
    assert kv_lens and all(x == [9] for x in kv_lens), kv_lens
    # DeltaNet-состояние и история PLE-свёртки накоплены на линейных слоях
    assert any(s is not None and s["state"] is not None
               for s in cache.delta)
    assert any(s is not None and s["hist"] is not None
               for s in cache.ple_conv)

    # чанки, пересекающие границы документов и стыки n-грамм
    for chunks in ([7] * 6, [1, 11, 1, 1, 15, 11], [39, 1]):
        got_ch, _ = run_cached(model, ids, chunks)
        err = (full - got_ch[0]).abs().max().item()
        assert err < 1e-4, f"чанковый кэш ({chunks}) разошёлся: {err}"
    print(f"OK: cached == full (token err={err_tok:.2e})")


def test_cached_batch_and_no_doc_mask():
    torch.manual_seed(1)
    cfg = tiny_config()
    model = QwenMoE(cfg)
    model.eval()
    ids = make_ids(2, 24, seed=2, eos_positions=[[7, 17], [11, 12, 19]])
    with torch.no_grad():
        full = model(ids, use_mtp=False)["logits"]
    got, _ = run_cached(model, ids, [1] * ids.shape[1])
    err = (full - got).abs().max().item()
    assert err < 1e-4, f"batch-кэш разошёлся: {err}"

    torch.manual_seed(3)
    cfg2 = tiny_config(mask_documents=False)
    model2 = QwenMoE(cfg2)
    model2.eval()
    with torch.no_grad():
        full2 = model2(ids, use_mtp=False)["logits"]
    got2, _ = run_cached(model2, ids, [5, 1, 9, 9])
    err2 = (full2 - got2).abs().max().item()
    assert err2 < 1e-4, f"кэш без маски документов разошёлся: {err2}"
    print(f"OK: batch-кэш и mask_documents=False (err={err:.2e}/{err2:.2e})")


def _greedy_ref(model, prompt, max_new_tokens, max_context):
    ids = [int(x) for x in prompt]
    out = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            ctx = torch.tensor([ids[-max_context:]], dtype=torch.long)
            logits = model(ctx, use_mtp=False, last_logits_only=True)["logits"][0, -1]
            nxt = int(logits.argmax())
            ids.append(nxt)
            out.append(nxt)
    return out


def test_generate_cache_window():
    torch.manual_seed(4)
    cfg = tiny_config()
    model = QwenMoE(cfg)
    model.eval()
    prompt = make_ids(1, 6, seed=5)[0].tolist()

    # окно сдвигается во время генерации -> кэш пересобирается
    for max_context, n_new in ((8, 6), (5, 4), (16, 5)):
        ref = _greedy_ref(model, prompt, n_new, max_context)
        got, _ = generate(model, prompt, max_new_tokens=n_new, temperature=0,
                          max_context=max_context, device="cpu")
        assert got == ref, (
            f"generate != полный форвард (max_context={max_context}): "
            f"{got} vs {ref}"
        )
    # промпт длиннее окна
    long_prompt = make_ids(1, 13, seed=6)[0].tolist()
    ref = _greedy_ref(model, long_prompt, 4, 5)
    got, _ = generate(model, long_prompt, max_new_tokens=4, temperature=0,
                      max_context=5, device="cpu")
    assert got == ref, f"длинный промпт: {got} vs {ref}"
    empty, _ = generate(model, prompt, max_new_tokens=0, temperature=0,
                        device="cpu")
    assert empty == []
    print("OK: generate с кэшем и скользящим max_context")


def test_eval_no_item_sync():
    torch.manual_seed(7)
    cfg = tiny_config()
    model = QwenMoE(cfg)
    model.eval()
    ids = make_ids(1, 16, seed=8, eos_positions=[[6]])
    orig_item = torch.Tensor.item

    def forbidden_item(self, *args, **kwargs):
        raise AssertionError("eval-форвард сделал .item() (GPU sync)")

    torch.Tensor.item = forbidden_item
    try:
        with torch.no_grad():
            out = model(ids, use_mtp=False)
    finally:
        torch.Tensor.item = orig_item
    assert torch.isfinite(out["logits"]).all()
    print("OK: eval-форвард без .item()-синхронизаций")


def main():
    test_cached_matches_full()
    test_cached_batch_and_no_doc_mask()
    test_generate_cache_window()
    test_eval_no_item_sync()
    print("ALL OK: кэш инференса")


if __name__ == "__main__":
    main()
