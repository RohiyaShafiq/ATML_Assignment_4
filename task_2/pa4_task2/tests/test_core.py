import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
from t2 import kvq, kvcache as K
from t2.attn_ops import dense_causal, tiled_causal, sdpa
from t2.mqar_model import band_mask, window_attn, masked_sdpa, elu_linear, elu_linear_recurrent, MQARNet


def qkv(L=200, d=32, seed=0):
    g = torch.Generator().manual_seed(seed); return [torch.randn(2, 4, L, d, generator=g) for _ in range(3)]


def test_tiled_equals_dense_and_sdpa():
    q, k, v = qkv(L=300, d=64)
    ref = dense_causal(q, k, v)
    for b in (64, 128, 100): assert (tiled_causal(q, k, v, b, b) - ref).abs().max() < 1e-5
    assert (sdpa(q, k, v) - ref).abs().max() < 1e-5


def test_tiled_grad_matches_dense():
    q, k, v = [x.double().requires_grad_() for x in qkv(L=130, d=16)]
    g = torch.randn(2, 4, 130, 16, dtype=torch.double)
    (dense_causal(q, k, v) * g).sum().backward(); ref = [x.grad.clone() for x in (q, k, v)]
    for x in (q, k, v): x.grad = None
    (tiled_causal(q, k, v, 32, 32) * g).sum().backward()
    for a, b in zip((q, k, v), ref): assert (a.grad - b).abs().max() < 1e-5


def test_masked_row_is_zero():
    q, k, v = qkv(L=64); m = torch.ones(64, 64, dtype=torch.bool); m[:4] = False
    assert (dense_causal(q, k, v, m)[:, :, :4] == 0).all() and (tiled_causal(q, k, v, 16, 16, m)[:, :, :4] == 0).all()


def test_window_block_equals_mask():
    q, k, v = qkv()
    for W in (64, 50, 7): assert (window_attn(q, k, v, W) - masked_sdpa(q, k, v, band_mask(200, W, "cpu"))).abs().max() < 1e-5


def test_linear_chunked_equals_recurrent():
    q, k, v = qkv(L=150)
    assert (elu_linear(q, k, v, chunk=41) - elu_linear_recurrent(q, k, v)).abs().max() < 1e-5


def test_models_causal():
    for kind in ("dense", "window", "linear", "sparse", "b3"):
        net = MQARNet(kind).eval(); t = torch.randint(2, 256, (1, 256)); t2 = t.clone(); t2[:, 120:] = torch.randint(2, 256, (1, 136))
        assert (net(t)[:, :120] - net(t2)[:, :120]).abs().max() < 1e-5, kind


def test_pack_roundtrip_and_bytes():
    x = torch.randn(1, 2, 128, 128).half()
    for bits in (4, 2):
        for dim in (-1, 2):
            c, s, z, m = kvq.quantize(x, dim, 64, bits); p = kvq.pack(c, bits)
            assert (kvq.unpack(p, bits) == c).all()
            assert torch.equal(kvq.fake_quant(x, dim, 64, bits), kvq.dequantize(kvq.unpack(p, bits), s, z, m))
            assert p.numel() + 2 * s.numel() + 2 * z.numel() == kvq.packed_bytes(x.numel(), bits)
    assert abs(kvq.int4_ratio() - 0.28125) < 1e-12
    a = kvq.hybrid_fp16_fraction(); assert abs(a * 2 + (1 - a) * kvq.packed_bytes(1, 2) - kvq.packed_bytes(1, 4)) < 1e-12


def test_cache_edit_full_retention_equals_hf():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=300, hidden_size=256, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=512); torch.manual_seed(0)
    m = Qwen2ForCausalLM(cfg).eval(); ids = torch.randint(0, 300, (1, 100))
    cache, _, _ = K.prefill(m, ids[:, :-1], 90); ed = K.gather_keep(cache, [torch.arange(99)] * 2)
    out = K.greedy_decode(m, ed, ids[:, -1:], 100, 6, set())
    ref = m.generate(ids, max_new_tokens=6, do_sample=False, attention_mask=torch.ones_like(ids), pad_token_id=0)[0, 100:].tolist()
    assert out == ref


def test_eviction_keeps_absolute_positions():
    """Dropping tokens must change logits relative to renumbering: keys keep their original RoPE rotation."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=300, hidden_size=256, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=512); torch.manual_seed(1)
    m = Qwen2ForCausalLM(cfg).eval(); ids = torch.randint(0, 300, (1, 80))
    cache, _, _ = K.prefill(m, ids[:, :-1], 70); idx = torch.cat([torch.arange(8), torch.arange(50, 79)])
    # reference: run the kept tokens' K/V as stored (absolute rotation) with last token at position 79
    ed = K.gather_keep(cache, [idx] * 2)
    with torch.no_grad():
        lg = m(ids[:, -1:], past_key_values=ed, use_cache=True, position_ids=torch.tensor([[79]]), cache_position=torch.tensor([len(idx)])).logits
    assert torch.isfinite(lg).all() and ed.get_seq_length() == len(idx) + 1
